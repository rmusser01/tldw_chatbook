"""Workspace presentation authoring must preserve the whole deck across versions."""

import json

import pytest

from .test_research_studio_deck import IMAGE, audio, device, ident, parent, save


def test_create_edit_reorder_and_reopen_a_workspace_project(tmp_path):
    from tldw_chatbook.Research_Workspace.studio_deck import (
        DeckMedia,
        DeckProject,
        new_project,
    )

    with device(tmp_path) as (text, store):
        wid = parent(text, ident())
        saved = store.create(
            wid,
            artifact_type="slides",
            title="Field study",
            **new_project("Field study"),
        )
        original = DeckProject(store, wid, saved)
        assert len(original.read()["slides"]) == 1
        saved = original.edit(
            0,
            title="First",
            content="Field\nwork",
            speaker_notes="Open",
            project_title="Results 🪨",
        )
        saved = DeckMedia(store, wid, saved).link(
            0, file_name="Map.png", file_bytes=IMAGE
        )
        saved = DeckMedia(store, wid, saved).link(
            0, file_name="Talk.wav", file_bytes=audio(1)
        )
        saved = DeckProject(store, wid, saved).insert(1)
        saved = DeckProject(store, wid, saved).edit(
            1,
            title="Second",
            content="Now first",
            speaker_notes="",
            project_title="Results 🪨",
        )
        saved = DeckProject(store, wid, saved).move(0, 1)
        with pytest.raises(ValueError):
            original.remove(0)
        assert saved.title == "Field study"
        assert saved.version == 7
    with device(tmp_path) as (_, store):
        saved = store.get(wid, saved.id)
        project = DeckProject(store, wid, saved)
        state = project.read()
        assert state["title"] == "Results 🪨"
        assert [slide["title"] for slide in state["slides"]] == ["Second", "First"]
        assert [s["speaker_notes"] for s in state["slides"]] == ["", "Open"]
        assert state["slides"][1]["content"] == "Field\nwork"
        assert state["slides"][0]["media"] == []
        assert [x["name"] for x in state["slides"][1]["media"]] == [
            "slide-2-image-1.png",
            "slide-2-audio.wav",
        ]
        assert "data_b64" not in json.dumps(state)
        media = DeckMedia(store, wid, saved)
        assert media.read(1, 1) == audio(1)
        updated = project.remove(1)
        data = json.loads(
            store.read_file(wid, saved.id, expected_version=updated.version)
        )
        assert "assets" not in data and len(data["slides"]) == 1
        with pytest.raises(ValueError):
            DeckProject(store, wid, updated).remove(0)


def test_project_edits_preserve_existing_layout_timing_links_and_note_text(tmp_path):
    from tldw_chatbook.Research_Workspace.studio_deck import DeckMedia, DeckProject

    with device(tmp_path) as (text, store):
        wid = parent(text, ident())
        data = {
            "title": "Project",
            "description": "About",
            "theme": "night",
            "slides": [
                {
                    "content": "Intro",
                    "order": 1,
                    "layout": "title",
                    "metadata": {
                        "studio": {"transition": "wipe", "manual_duration_ms": 5200}
                    },
                },
                {"content": "Closing", "order": 2, "speaker_notes": "End"},
            ],
        }
        saved = store.create(
            wid,
            artifact_type="slides",
            title="Card",
            content="My own text",
            file_name="tour.json",
            file_bytes=json.dumps(data).encode(),
        )
        for index in (0, 1):
            saved = DeckMedia(store, wid, saved).link(
                index, file_name="map.png", file_bytes=IMAGE
            )
        saved = DeckProject(store, wid, saved).edit(
            0, title="New", content="Map", speaker_notes="Details", project_title="Tour"
        )
        saved = DeckProject(store, wid, saved).insert(0)
        saved = DeckProject(store, wid, saved).remove(2)
        result = json.loads(
            store.read_file(wid, saved.id, expected_version=saved.version)
        )
        assert [s["order"] for s in result["slides"]] == [0, 1]
        assert (
            result["slides"][1]["metadata"]["studio"]
            == data["slides"][0]["metadata"]["studio"]
        )
        assert result["slides"][1]["layout"] == "title"
        assert result["theme"] == "night" and result["description"] == "About"
        assert saved.content == "My own text"
        assert len(result["assets"]) == 1
        assert DeckMedia(store, wid, saved).read(1, 0) == IMAGE


def test_invalid_project_edits_are_atomic(tmp_path):
    from tldw_chatbook.Research_Workspace.studio_deck import DeckProject, new_project

    with device(tmp_path) as (text, store):
        wid = parent(text, ident())
        saved = save(store, wid)
        project = DeckProject(store, wid, saved)
        for bad in ("  ", None, "a" * 1025, "a\x00b"):
            with pytest.raises(ValueError):
                new_project(bad)
        for bad in (-1, 3, True):
            with pytest.raises(ValueError):
                project.insert(bad)
            with pytest.raises(ValueError):
                project.move(0, bad)
        with pytest.raises(ValueError):
            project.edit(
                0,
                title="Oops",
                content="x" * (4 * 1024 * 1024),
                speaker_notes="",
                project_title="Project",
            )
        with pytest.raises(ValueError):
            project.edit(
                0, title=None, content="a", speaker_notes="", project_title="Project"
            )
        with pytest.raises(ValueError):
            DeckProject(store, "other", saved).read()
        assert store.get(wid, saved.id) == saved
