"""Exercise Settings, real native Studio readers, source translation and offline reopen."""

import asyncio
from uuid import uuid4

import pytest

from Tests.Sync_Interop import test_research_workspace_sources_live as sources
from tldw_chatbook.Research_Workspace import (
    ResearchWorkspaceController,
    WorkspaceDataSource,
)
from tldw_chatbook.Research_Workspace.studio_drafts import generate_studio_draft
from tldw_chatbook.UI.Screens.settings_screen import SettingsScreen
from tldw_chatbook.UI.Settings_Modules.reading_sync import _capture, _run
from tldw_chatbook.Workspaces.research_studio import ResearchStudioStore

pytestmark = sources.pytestmark
reading_home = sources.reading_home
KINDS = ("summary", "report", "flashcards", "quiz")


async def exchange(device, *, review=False, decision=None):
    screen = SettingsScreen(device.app)
    action = await asyncio.to_thread(
        _capture, screen, "research-studio-review" if review else "research-studio"
    )
    return await asyncio.to_thread(_run, screen, action, decision)


def _generated(kind, source, workspace):
    """Use the native Studio client's generated draft format with home-only Study handles."""
    sid, media = source["id"], source["media_id"]
    data = {}
    if kind == "flashcards":
        data = dict(flashcards=[dict(front="Rock?", back="Granite")], deckId=19)
    if kind == "quiz":
        data = dict(
            questions=[
                dict(
                    question="Rock?",
                    answer="Granite",
                    options=["Granite", "Silt"],
                    explanation="Crystals",
                    sourceMediaId=media,
                )
            ],
            quizId=53,
        )
    if data:
        data.update(workspaceId=workspace, sourceMediaIds=[media])
    uid = str(uuid4())
    coverage = dict(
        selectedSourceIds=[sid],
        usableSources=[dict(sourceId=sid, mediaId=media, title="Survey")],
        skippedSources=[],
        truncatedSources=[],
        minimumUsableSourcesMet=True,
    )
    client = dict(id=uid, schemaVersion=1, data=data, sourceCoverage=coverage)
    return dict(
        id=uid,
        artifact_type=kind,
        title="Home " + kind,
        content="# Granite – " + kind + "\n\nFindings 🪨",
        status="completed",
        preview_text="Findings",
        summary="Stone",
        version_metadata=dict(workspaceClient=client),
        source_lineage=dict(
            sources=[dict(sourceId=sid, mediaId=media, title="Survey")]
        ),
    )


@pytest.mark.timeout(1500)
@pytest.mark.parametrize("reading_home", ["research_sources"], indirect=True)
async def test_generated_studio_outputs_between_native_libraries(
    reading_home, tmp_path, monkeypatch
):
    home, url, key = reading_home
    desktop = tmp_path / "desktop"
    sources.create_home_media(home, "other.txt", b"Another sample", "Survey")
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
                device,
                desktop,
                "survey.txt",
                b"Granite crystals form slowly underground.",
                "Survey",
            )
            sid = await sources.attach(research, ref, media)
            controller = ResearchWorkspaceController(
                {WorkspaceDataSource.LOCAL: research}
            )
            controller.select_workspace(ref)
            local = {}
            for kind in KINDS:
                draft = await generate_studio_draft(controller, kind)
                local[kind] = store.create(wid, **draft)
        await sources.enroll_workspaces(device)
        await sources.settings(
            device, "#settings-manual-sync-media", "Enable Media file sync"
        )
        await sources.sync_media(device)
        await sources.exchange(device)
        await sources.exchange(device)
        home_id = sources.workspaces.home_rows(home)["Field survey"]["id"]
        path = f"{sources.WORKSPACES}/{home_id}"
        [(_, source)] = sources.originals(home, path + "/sources")
        assert source["id"] != sid and source["media_id"] != int(media)
        path += "/artifacts"

        def rows():
            return {a["title"]: a for a in home.get(path).raise_for_status().json()}

        def saved():
            page, n = store.list(wid)
            assert len(page) == n
            return {a.title: a for a in page}

        for kind in KINDS:
            home.post(path, json=_generated(kind, source, home_id)).raise_for_status()
        # The unrelated Notes preview may be blocked on this Media-only home.
        await sources.settings(
            device,
            "#settings-research-studio",
            "Research Studio artifacts…",
            allow_hold=True,
        )
        action = await asyncio.to_thread(
            _capture, SettingsScreen(device.app), "research-studio"
        )
        assert action.selected
        assert len(rows()) == len(saved()) == 4
        result = await exchange(device)
        here, there = saved(), rows()
        assert len(here) == len(there) == 8, (result, here.keys(), there.keys())
        assert await exchange(device, review=True) == []
        for kind in KINDS:
            original = local[kind]
            uploaded = there[original.title]
            assert (
                uploaded["content"] == original.content
                and uploaded["artifact_type"] == kind
            )
            [ref_home] = uploaded["source_lineage"]["sources"]
            assert (ref_home["sourceId"], ref_home["mediaId"]) == (
                source["id"],
                source["media_id"],
            )
            native = there["Home " + kind]
            restored = here[native["title"]]
            assert restored.source_ids == (sid,) and restored.artifact_type == kind
            assert (
                restored.content == native["content"]
                and restored.summary == "Stone"
                and restored.preview_text == "Findings"
            )
            assert restored.metadata["sourceCoverage"]["selectedSourceIds"] == [sid]
            client_data = uploaded["version_metadata"]["workspaceClient"]["data"]
            if kind == "quiz":
                assert client_data["questions"] == [
                    dict(
                        original.data["questions"][0], sourceMediaId=source["media_id"]
                    )
                ]
                assert restored.data == dict(
                    questions=[
                        dict(
                            question="Rock?",
                            answer="Granite",
                            options=["Granite", "Silt"],
                            explanation="Crystals",
                            sourceMediaId=int(media),
                        )
                    ],
                    sourceMediaIds=[int(media)],
                )
            if kind == "flashcards":
                assert client_data == original.data
                assert restored.data == dict(
                    flashcards=[dict(front="Rock?", back="Granite")],
                    sourceMediaIds=[int(media)],
                )
            home.put(
                path + "/" + uploaded["id"],
                json=dict(
                    version=uploaded["version"], content="Edited on server " + kind
                ),
            ).raise_for_status()
            store.update(
                wid,
                restored.id,
                expected_version=restored.version,
                content="Edited offline " + kind,
            )
        await exchange(device)
        assert await exchange(device, review=True) == []
        after = rows()
        for kind in KINDS:
            assert after["Home " + kind]["content"] == "Edited offline " + kind
            assert store.get(wid, local[kind].id).content == "Edited on server " + kind
        assert (
            after["Home quiz"]["version_metadata"]["workspaceClient"]["data"]["quizId"]
            == 53
        )
        await exchange(device)
        assert rows() == after
        # Remove a saved output from each product. Sources and the other snapshots survive.
        a = after[local["summary"].title]
        home.delete(path + "/" + a["id"]).raise_for_status()
        b = saved()["Home report"]
        store.delete(wid, b.id, expected_version=b.version)
        await exchange(device)
        assert (
            rows()["Home report"]["version_metadata"]["workspaceClient"][
                "removedFromStudio"
            ]
            is True
        )
        assert store.get(wid, local["summary"].id) is None
        expected = saved()
        assert len(expected) == 6
    async with sources.workspaces.chatbook(desktop, url, key, monkeypatch) as (
        _,
        registry,
        _,
    ):
        reopened = ResearchStudioStore(registry)
        page, n = reopened.list(wid)
        assert n == 6 and {a.title: a for a in page} == expected
