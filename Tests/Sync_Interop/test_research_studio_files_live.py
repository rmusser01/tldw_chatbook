"""Drive Studio file opt-in and both native readers against an authenticated home."""

import asyncio
import base64
import io
import json
import struct
import wave
import zipfile
import zlib

import pytest

from Tests.Sync_Interop import test_research_studio_live as studio
from tldw_chatbook.Workspaces.research_studio import ResearchStudioStore

sources = studio.sources
pytestmark = studio.pytestmark
reading_home = studio.reading_home

# Two 32x32 frames of solid blue encoded as MPEG-4. Tests need no media programs.
_CLIP = base64.b64decode(
    "AAAAHGZ0eXBpc29tAAACAGlzb21pc28ybXA0MQAAA11tb292AAAAbG12aGQAAAAAAAAAAAAAAAAAAAPo"
    "AAAB9AABAAABAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAEAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACAAACh3RyYWsAAABcdGtoZAAAAAMAAAAAAAAAAAAAAAEAAAAA"
    "AAAB9AAAAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAEAAAAAAIAAA"
    "ACAAAAAAACRlZHRzAAAAHGVsc3QAAAAAAAAAAQAAAfQAAAAAAAEAAAAAAf9tZGlhAAAAIG1kaGQAAAAA"
    "AAAAAAAAAAAAAEAAAAAgAFXEAAAAAAAtaGRscgAAAAAAAAAAdmlkZQAAAAAAAAAAAAAAAFZpZGVvSGFu"
    "ZGxlcgAAAAGqbWluZgAAABR2bWhkAAAAAQAAAAAAAAAAAAAAJGRpbmYAAAAcZHJlZgAAAAAAAAABAAAA"
    "DHVybCAAAAABAAABanN0YmwAAADqc3RzZAAAAAAAAAABAAAA2m1wNHYAAAAAAAAAAQAAAAAAAAAAAAAA"
    "AAAAAAAAIAAgAEgAAABIAAAAAAAAAAETTGF2YzYyLjI4LjEwMCBtcGVnNAAAAAAAAAAAAAAAAAAY//8A"
    "AABgZXNkcwAAAAADgICATwABAASAgIBBIBEAAAAAAw1AAAAC8AWAgIAvAAABsAEAAAG1iRMAAAEAAAAB"
    "IADEjYgAJQEEBBRDAAABskxhdmM2Mi4yOC4xMDAGgICAAQIAAAAQcGFzcAAAAAEAAAABAAAAFGJ0cnQA"
    "AAAAAAMNQAAAAvAAAAAYc3R0cwAAAAAAAAABAAAAAgAAEAAAAAAUc3RzcwAAAAAAAAABAAAAAQAAABxz"
    "dHNjAAAAAAAAAAEAAAABAAAAAgAAAAEAAAAcc3RzegAAAAAAAAAAAAAAAgAAACQAAAALAAAAFHN0Y28A"
    "AAAAAAAAAQAAA4kAAABidWR0YQAAAFptZXRhAAAAAAAAACFoZGxyAAAAAAAAAABtZGlyYXBwbAAAAAAA"
    "AAAAAAAAAC1pbHN0AAAAJal0b28AAAAdZGF0YQAAAAEAAAAATGF2ZjYyLjEyLjEwMAAAAAhmcmVlAAAA"
    "N21kYXQAAAGzABAHAAABthMCjBUNsDwC2Ntv3wAAwkYKhtgeAWxtt+8AAAG2V4EdAADCbw=="
)


def _chunk(key, body):
    return (
        struct.pack(">I", len(body))
        + key
        + body
        + struct.pack(">I", zlib.crc32(key + body))
    )


def presentation_files(seed):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        for name in (
            "[Content_Types].xml",
            "ppt/presentation.xml",
            "ppt/slides/slide1.xml",
        ):
            archive.writestr(name, f"<test>{seed}</test>")
    return {
        "PDF": (f"Review {seed}.pdf", f"%PDF-1.7\n% revision {seed}\n%%EOF".encode()),
        "PPTX": (f"Review {seed}.pptx", stream.getvalue()),
    }


def originals(seed):
    """Use independently distinguishable files, including a multi-chunk WAV."""
    stream = io.BytesIO()
    with wave.open(stream, "wb") as audio:
        audio.setparams((1, 2, 44100, 0, "NONE", "not compressed"))
        audio.writeframes((struct.pack("<h", seed * 256) + bytes(198)) * 2700)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
        + _chunk(b"IDAT", zlib.compress(bytes([0, 80, 120, seed])))
        + _chunk(b"IEND", b"")
    )
    deck = dict(
        title=f"Survey {seed}",
        description=None,
        theme="default",
        slides=[
            dict(
                order=1,
                layout="title",
                title="Field survey",
                content=f"Observation {seed}",
                speaker_notes="Discuss samples",
            )
        ],
    )
    return {
        "audio_overview": (f"Talk {seed}.wav", stream.getvalue()),
        "video_overview": (
            f"Clip {seed}.mp4",
            _CLIP + struct.pack(">I4sI", 12, b"free", seed),
        ),
        "slides": (f"Survey {seed}.json", json.dumps(deck, indent=2).encode()),
        "infographic": (f"Map {seed}.png", png),
    }


@pytest.mark.timeout(1500)
@pytest.mark.parametrize("reading_home", ["research_studio_files"], indirect=True)
async def test_saved_originals_transfer_in_both_directions(
    reading_home, tmp_path, monkeypatch
):
    home, url, key, write_studio_files = reading_home
    desktop = tmp_path / "desktop"
    local, remote, replacement = originals(1), originals(2), originals(3)
    sources.create_home_media(home, "other.txt", b"Independent record", "Other")
    async with sources.workspaces.chatbook(desktop, url, key, monkeypatch) as (
        device,
        registry,
        _,
    ):
        store = ResearchStudioStore(registry)
        with sources.local_research(device) as research:
            ref = (await research.create_workspace(name="Field survey")).ref
            wid = ref.workspace_id
            media = sources.create_local_media(
                device, desktop, "survey.txt", b"Field observation.", "Survey"
            )
            sid = await sources.attach(research, ref, media)
            for kind, (name, data) in local.items():
                store.create(
                    wid,
                    artifact_type=kind,
                    title="Local " + kind,
                    source_ids=(sid,),
                    content="Field notes",
                    file_name=name,
                    file_bytes=data,
                )
        await sources.enroll_workspaces(device)
        await sources.settings(
            device, "#settings-manual-sync-media", "Enable Media file sync"
        )
        await sources.sync_media(device)
        await sources.exchange(device)
        await sources.exchange(device)
        home_id = sources.workspaces.home_rows(home)["Field survey"]["id"]
        root = f"{sources.WORKSPACES}/{home_id}"
        [(_, source)] = sources.originals(home, root + "/sources")
        assert source["id"] != sid and source["media_id"] != int(media)
        path = root + "/artifacts"

        def rows():
            return {
                row["title"]: row for row in home.get(path).raise_for_status().json()
            }

        def saved():
            page, count = store.list(wid)
            assert count == len(page)
            return {row.title: row for row in page}

        def put(row, original):
            name, data = original
            return (
                home.put(
                    f"{path}/{row['id']}/file",
                    params={"version": row["version"], "filename": name},
                    content=data,
                    headers={"Content-Type": "application/octet-stream"},
                )
                .raise_for_status()
                .json()
            )

        def read(row):
            return (
                home.get(f"{path}/{row['id']}/file", params={"version": row["version"]})
                .raise_for_status()
                .content
            )

        drafts = {kind: studio._generated(kind, source, home_id) for kind in remote}
        generated = await asyncio.to_thread(
            write_studio_files, home_id, source, drafts, remote
        )
        for kind, draft in generated.items():
            row = home.post(path, json=draft).raise_for_status().json()
            assert read(row) == remote[kind][1], kind

        await studio.exchange(device)
        await studio.exchange(device)
        assert len(rows()) == len(saved()) == 4
        await sources.settings(
            device,
            "#settings-research-studio-files",
            "Research Studio files…",
            allow_hold=True,
        )
        assert len(rows()) == len(saved()) == 4
        result = await studio.exchange(device)
        here, there = saved(), rows()
        assert len(here) == len(there) == 8, (result, here.keys(), there.keys())
        assert await studio.exchange(device, review=True) == []
        expected = {}
        for kind, (name, data) in local.items():
            uploaded = there["Local " + kind]
            assert read(uploaded) == data
            assert uploaded["version_metadata"]["studioFile"]["display_name"] == name
            assert uploaded["content"] == "Field notes"
            [link] = uploaded["source_lineage"]["sources"]
            assert (link["sourceId"], link["mediaId"]) == (
                source["id"],
                source["media_id"],
            )
            received = here["Home " + kind]
            assert received.source_ids == (sid,)
            assert received.file["display_name"].endswith(
                "." + remote[kind][0].rsplit(".", 1)[1]
            )
            assert received.metadata["sourceCoverage"]["selectedSourceIds"] == [sid]
            assert (
                store.read_file(wid, received.id, expected_version=received.version)
                == remote[kind][1]
            )
            replacement_row = put(uploaded, replacement[kind])
            updated = store.update(
                wid,
                received.id,
                expected_version=received.version,
                file_name=name,
                file_bytes=data,
            )
            expected[received.title] = data
            expected[uploaded["title"]] = replacement[kind][1]
            if kind == "slides":
                for title, actual, previous in (
                    (
                        received.title,
                        store.read_file(
                            wid, updated.id, expected_version=updated.version
                        ),
                        remote[kind][1],
                    ),
                    (uploaded["title"], read(replacement_row), data),
                ):
                    assert json.loads(actual) == {
                        **json.loads(expected[title]),
                        "history": {"versions": [json.loads(previous)]},
                    }
                    expected[title] = actual

        # Include non-project presentations, which use Studio card history.
        first, second = presentation_files(1), presentation_files(2)
        for title, (name, data) in first.items():
            store.create(
                wid,
                artifact_type="slides",
                title=title,
                source_ids=(sid,),
                file_name=name,
                file_bytes=data,
            )
        result = await studio.exchange(device)
        after = rows()
        pptx = saved()["PPTX"]
        store.update(
            wid,
            pptx.id,
            expected_version=pptx.version,
            file_name=second["PPTX"][0],
            file_bytes=second["PPTX"][1],
        )
        put(after["PDF"], second["PDF"])
        expected.update({title: data for title, (_, data) in second.items()})
        await studio.exchange(device)
        after = rows()
        for title, row in saved().items():
            assert read(after[title]) == expected[title], (result, title)
            assert (
                store.read_file(wid, row.id, expected_version=row.version)
                == expected[title]
            ), (result, title)
        await studio.exchange(device)
        assert after == rows()
        # Download both timelines, then restore in each direction, including older bytes.
        previous = {title: data for title, (_, data) in first.items()}
        for kind in ("audio_overview", "video_overview", "infographic"):
            previous["Home " + kind] = remote[kind][1]
            previous["Local " + kind] = local[kind][1]
        here = saved()
        for title in previous:
            row = here[title]
            history = store.versions(wid, row.id, expected_version=row.version)
            native = studio.versions(home, path, after[title])
            assert len(native) == len(history) == 2
            assert [v.file for v in history] == [v["file"] for v in native]
            if title.startswith("Home ") or title == "PPTX":
                studio.restore(home, path, after[title], 1)
            else:
                store.restore_version(wid, row.id, 1, expected_version=row.version)
        result = await studio.exchange(device)
        after, here = rows(), saved()
        for title, data in previous.items():
            row = here[title]
            assert store.read_file(wid, row.id, expected_version=row.version) == data, (
                result,
                title,
            )
            assert read(after[title]) == data
            history = store.versions(wid, row.id, expected_version=row.version)
            native = studio.versions(home, path, after[title])
            assert len(history) == len(native) == 3 and native[0] == native[2]
            assert [v.file for v in history] == [v["file"] for v in native]
            assert history[1].file != history[0].file
            assert all(v.source_ids == (sid,) for v in history)
        expected.update(previous)
        await studio.exchange(device)
        assert rows() == after
        home.delete(path + "/" + after["Local slides"]["id"]).raise_for_status()
        remove = saved()["Home video_overview"]
        store.delete(wid, remove.id, expected_version=remove.version)
        await studio.exchange(device)
        assert (
            rows()[remove.title]["version_metadata"]["workspaceClient"][
                "removedFromStudio"
            ]
            is True
        )
        del expected[remove.title], expected["Local slides"]
        assert saved().keys() == expected.keys()
        assert await studio.exchange(device, review=True) == []

    async with sources.workspaces.chatbook(desktop, url, key, monkeypatch) as (
        _,
        registry,
        _,
    ):
        reopened = ResearchStudioStore(registry)
        page, count = reopened.list(wid)
        assert count == 8
        for row in page:
            assert (
                reopened.read_file(wid, row.id, expected_version=row.version)
                == expected[row.title]
            )
