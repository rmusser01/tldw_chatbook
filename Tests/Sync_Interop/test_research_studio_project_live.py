"""Author both ways with the actual Studio owners and compare the separate Slides history."""

import asyncio
from contextlib import closing
import json
import sqlite3
from uuid import uuid4

import pytest

from Tests.Sync_Interop import test_research_studio_deck_live as decks
from tldw_chatbook.Research_Workspace.studio_deck import (
    DeckMedia,
    DeckProject,
    new_project,
)
from tldw_chatbook.Workspaces.research_studio import ResearchStudioStore

sources = decks.sources
studio = decks.studio
pytestmark = decks.pytestmark
reading_home = decks.reading_home


def append_snapshot(document):
    """Expected project after a change that keeps all media links."""
    previous = json.loads(document)
    past = previous.setdefault("history", {"versions": []})
    past["versions"].append(
        {k: v for k, v in previous.items() if k not in ("history", "assets")}
    )
    return past


def specialist_history(tmp_path):
    # Read the separate library independently, including all prior versions.
    path = tmp_path / "home/users/1/Slides.db"
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
        original = db.execute("SELECT * FROM presentations ORDER BY id").fetchall()
        versions = db.execute(
            "SELECT * FROM presentations_versions ORDER BY presentation_id,version"
        ).fetchall()
    assert len(original) == len(versions) == 1
    return original, versions


@pytest.mark.timeout(1200)
@pytest.mark.parametrize("reading_home", ["research_studio_files"], indirect=True)
async def test_editable_presentations_on_both_workspace_owners(
    reading_home, tmp_path, monkeypatch
):
    home, url, key, write_native = reading_home
    desktop = tmp_path / "desktop"
    local, generated = decks.samples(7), decks.samples(8)
    image, voice = local["infographic"][1], local["audio_overview"][1]
    picture, talk = generated["infographic"][1], generated["audio_overview"][1]
    sources.create_home_media(home, "other.txt", b"Another source", "Other")
    async with sources.workspaces.chatbook(desktop, url, key, monkeypatch) as (
        device,
        registry,
        _,
    ):
        store = ResearchStudioStore(registry)
        with sources.local_research(device) as research:
            ref = (await research.create_workspace(name="Expedition")).ref
            wid = ref.workspace_id
            media = sources.create_local_media(
                device, desktop, "Field.txt", b"Evidence.", "Field"
            )
            sid = await sources.attach(research, ref, media)
        saved = store.create(
            wid,
            title="Local",
            artifact_type="slides",
            source_ids=(sid,),
            **new_project("Local"),
        )
        saved = DeckProject(store, wid, saved).edit(
            0,
            project_title="Trees",
            title="Pines",
            content="Forest",
            speaker_notes="Point north",
        )
        saved = DeckMedia(store, wid, saved).link(
            0, file_name="map.png", file_bytes=image
        )
        saved = DeckMedia(store, wid, saved).link(
            0, file_name="voice.wav", file_bytes=voice
        )
        saved = DeckProject(store, wid, saved).insert(1)

        await sources.enroll_workspaces(device)
        await sources.settings(
            device, "#settings-manual-sync-media", "Enable Media file sync"
        )
        await sources.sync_media(device)
        await sources.exchange(device)
        await sources.exchange(device)
        workspace = sources.workspaces.home_rows(home)["Expedition"]["id"]
        root = f"{sources.WORKSPACES}/{workspace}"
        [(_, source)] = sources.originals(home, root + "/sources")
        assert source["id"] != sid and source["media_id"] != int(media)
        path = root + "/artifacts"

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

        def write(row, deck):
            return home.put(
                f"{path}/{row['id']}/file",
                params={"version": row["version"], "filename": "Presentation.json"},
                headers={"Content-Type": "application/octet-stream"},
                content=json.dumps(deck).encode(),
            )

        def here():
            return {item.title: item for item in store.list(wid)[0]}

        def original(row):
            return store.read_file(wid, row.id, expected_version=row.version)

        drafts = await asyncio.to_thread(
            write_native,
            workspace,
            source,
            {"slides": studio._generated("slides", source, workspace)},
            generated,
        )
        card = home.post(path, json=drafts["slides"]).raise_for_status().json()
        before = specialist_history(tmp_path)
        imported = read(card)
        independent = json.loads(imported)
        independent["title"] = "Server"
        independent["slides"][1]["content"] = "Summit"
        created = (
            write({"id": str(uuid4()), "version": 0}, independent)
            .raise_for_status()
            .json()
        )
        assert created["version"] == 1

        await studio.exchange(device)
        await sources.settings(
            device,
            "#settings-research-studio-files",
            "Research Studio files…",
            allow_hold=True,
        )
        assert len(rows()) == 2 and len(here()) == 1
        await studio.exchange(device)
        there, local_rows = rows(), here()
        assert there.keys() == local_rows.keys() == {"Local", "Server", "Home slides"}
        assert read(there["Local"]) == original(saved)
        assert (
            there["Local"]["source_lineage"]["sources"][0]["sourceId"] == source["id"]
        )
        assert local_rows["Home slides"].source_ids == (sid,)
        assert original(local_rows["Home slides"]) == imported
        assert json.loads(original(local_rows["Server"])) == independent

        # Reverse the direction for all three cards. Move the narrated slide
        # in each editor and replace a recording on the pinned generated card.
        earlier = append_snapshot(original(saved))
        outgoing = json.loads(read(there["Local"]))
        outgoing["slides"].reverse()
        for index, slide in enumerate(outgoing["slides"]):
            slide["order"] = index
        outgoing["slides"][1].update(
            title="From server", content="Conifers", speaker_notes="Point south"
        )
        write(there["Local"], outgoing).raise_for_status()
        assert write(there["Local"], independent).status_code == 409
        project = DeckProject(store, wid, local_rows["Server"])
        received = project.edit(
            1,
            title="From Chatbook",
            content="Peak",
            speaker_notes="Pause",
            project_title="Trail",
        )
        received = DeckProject(store, wid, received).move(1, 0)
        edited = DeckMedia(store, wid, local_rows["Home slides"]).link(
            1, file_name="new.wav", file_bytes=voice
        )
        edited = DeckProject(store, wid, edited).edit(
            0,
            title="First stop",
            content="Research",
            speaker_notes="Intro",
            project_title="Route",
        )

        await studio.exchange(device)
        after = rows()
        assert {k: v["id"] for k, v in there.items()} == {
            k: v["id"] for k, v in after.items()
        }
        assert read(after["Server"]) == original(received)
        assert read(after["Home slides"]) == original(edited)
        assert (
            "presentationId"
            not in after["Home slides"]["version_metadata"]["workspaceClient"]
        )
        assert (
            after["Home slides"]["source_lineage"]["sources"][0]["sourceId"]
            == source["id"]
        )
        assert specialist_history(tmp_path) == before
        outgoing["history"] = earlier
        assert json.loads(original(here()["Local"])) == outgoing
        assert len(outgoing["history"]["versions"]) == 5
        moved = json.loads(read(after["Server"]))["slides"][0]
        assert (moved["title"], moved["speaker_notes"]) == ("From Chatbook", "Pause")
        assert moved["metadata"]["studio"]["manual_duration_ms"] == 7500
        assert DeckMedia(store, wid, here()["Local"]).read(1, 1) == voice
        await studio.exchange(device)
        assert rows() == after and await studio.exchange(device, review=True) == []

        # Both edits made between runs survive. Restore the exact generated
        # project in Chatbook, including its earlier recording, then bring back
        # the intervening workspace version through the home file API.
        project = DeckProject(store, wid, edited)
        assert len(project.versions()) == 3
        assert project.read(1)["title"] == json.loads(imported)["title"]
        restored = project.restore(1)
        assert DeckMedia(store, wid, restored).read(1, 1) == talk
        await studio.exchange(device)
        pinned = rows()["Home slides"]
        state = json.loads(read(pinned))
        assert read(pinned) == original(restored)
        assert len(state["history"]["versions"]) == 3
        assert {k: v for k, v in state.items() if k != "history"} == json.loads(
            imported
        )
        assert write(after["Home slides"], independent).status_code == 409
        previous = state["history"]["versions"][2]
        assert previous["title"] == "Route"
        # Reconstruct this earlier version using current and historical assets.
        assets = {**state["assets"], **state["history"]["assets"]}
        early = previous["slides"]
        refs = {img["asset_ref"] for s in early for img in s["metadata"]["images"]}
        refs.add(early[1]["metadata"]["studio"]["audio"]["asset_ref"])
        replay = {**previous, "assets": {ref: assets[ref] for ref in refs}}
        write(pinned, replay).raise_for_status()
        await studio.exchange(device)
        after = rows()
        arrived = here()["Home slides"]
        assert original(arrived) == read(after["Home slides"])
        local_project = DeckProject(store, wid, arrived)
        assert len(local_project.versions()) == 5
        assert local_project.read(4) == local_project.read(1)
        assert local_project.read(3) == local_project.read()
        assert DeckMedia(store, wid, arrived).read(1, 1) == voice
        assert specialist_history(tmp_path) == before
        await studio.exchange(device)
        assert rows() == after and await studio.exchange(device, review=True) == []

        # Racing changes to one project are held until an explicit review.
        offline = DeckProject(store, wid, received).remove(1)
        competing = json.loads(read(after["Server"]))
        competing["slides"][0]["content"] = "Home edit"
        previous_history = append_snapshot(read(after["Server"]))
        write(after["Server"], competing).raise_for_status()
        competing["history"] = previous_history
        await studio.exchange(device)
        [conflict] = await studio.exchange(device, review=True)
        assert conflict["reason"] == "independent_edits"
        assert here()["Server"] == offline
        assert json.loads(read(rows()["Server"])) == competing
        await studio.exchange(device, review=True, decision=(conflict, "home"))
        await studio.exchange(device)
        assert not await studio.exchange(device, review=True)
        assert json.loads(original(here()["Server"])) == competing
        final = rows()
        assert len(final) == 3
        expected = {name: read(row) for name, row in final.items()}
        assert specialist_history(tmp_path) == before

    async with sources.workspaces.chatbook(desktop, url, key, monkeypatch) as (
        _,
        registry,
        _,
    ):
        store = ResearchStudioStore(registry)
        assert {name: original(item) for name, item in here().items()} == expected
        reopened = DeckProject(store, wid, here()["Home slides"])
        assert len(reopened.versions()) == 5
        assert reopened.read(1) == reopened.read(4)
        assert reopened.read(3) == reopened.read()
        for name, index, png, wav in (
            ("Local", 1, image, voice),
            ("Server", 0, picture, talk),
            ("Home slides", 1, picture, voice),
        ):
            media_view = DeckMedia(store, wid, here()[name])
            assert media_view.read(index, 0) == png
            assert media_view.read(index, 1) == wav
