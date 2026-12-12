"""Offline slide relationships and original byte retention in WorkspaceDB."""

import base64
import json

import pytest

from .test_research_studio_files import audio, files_owner
from .test_research_studio_sync import device, ident, parent

IMAGE = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)
DECK = {
    "title": "Survey",
    "slides": [
        {"content": "Welcome", "title": "Start", "speaker_notes": "Greet visitors"},
        {"content": "Take a look", "title": "Map"},
    ],
}


def save(store, wid):
    return store.create(
        wid,
        title="Walk",
        artifact_type="slides",
        file_name="Walk.json",
        file_bytes=json.dumps(DECK).encode(),
    )


def test_link_remove_replace_and_reopen_slide_originals(tmp_path):
    from tldw_chatbook.Research_Workspace.studio_deck import DeckMedia

    with device(tmp_path) as (text, store):
        wid = parent(text, ident())
        saved = save(store, wid)

        def view():
            return DeckMedia(store, wid, saved)

        assert view().slides() == [
            {"title": "Start", "media": []},
            {"title": "Map", "media": []},
        ]
        for index in (0, 1):
            saved = view().link(
                index, file_name="private-location.png", file_bytes=IMAGE
            )
        saved = view().link(1, file_name="Intro.wav", file_bytes=audio(1))
        slides = view().slides()
        assert [item["kind"] for item in slides[1]["media"]] == ["image", "audio"]
        assert slides[1]["media"][1]["name"] == "slide-2-audio.wav"
        assert view().read(1, 1) == audio(1)
        data = store.read_file(wid, saved.id, expected_version=saved.version)
        assert b"private-location" not in data
        assert len(json.loads(data)["assets"]) == 2
        saved = view().remove(0, 0)
        assert view().slides()[0]["media"] == []
        assert view().read(1, 0) == IMAGE
        saved = view().link(1, file_name="Other.wav", file_bytes=audio(2))
        assert view().read(1, 1) == audio(2)
        assert (
            len(
                json.loads(
                    store.read_file(wid, saved.id, expected_version=saved.version)
                )["assets"]
            )
            == 2
        )

    with device(tmp_path) as (_, store):
        saved = store.get(wid, saved.id)
        assert view().read(1, 0) == IMAGE
        assert view().read(1, 1) == audio(2)
        saved = view().remove(1, 1)
        saved = view().remove(1, 0)
        assert (
            json.loads(
                store.read_file(
                    wid, saved.id, expected_version=saved.version, current_only=True
                )
            )
            == DECK
        )


def test_stale_wrong_workspace_and_invalid_edits_leave_saved_deck_intact(tmp_path):
    from tldw_chatbook.Research_Workspace.studio_deck import DeckMedia

    with device(tmp_path) as (text, store):
        wid = parent(text, ident())
        saved = save(store, wid)
        deck = DeckMedia(store, wid, saved)
        for slide, name, data in [
            (1, "map.png", audio()),
            (-1, "x.wav", audio()),
            (2, "map.png", IMAGE),
            (True, "x.png", IMAGE),
            (0, "x.exe", IMAGE),
        ]:
            with pytest.raises(ValueError):
                deck.link(slide, file_name=name, file_bytes=data)
        assert store.get(wid, saved.id) == saved
        with pytest.raises(ValueError):
            DeckMedia(store, "wrong", saved).slides()
        with pytest.raises(ValueError):
            deck.remove(0, -1)
        edited = deck.link(0, file_name="x.png", file_bytes=IMAGE)
        with pytest.raises(ValueError):
            deck.link(1, file_name="y.png", file_bytes=IMAGE)
        with pytest.raises(ValueError):
            deck.slides()
        assert store.get(wid, saved.id) == edited


def test_pending_upload_replays_whole_old_deck_after_narration_edit_and_restart(
    tmp_path,
):
    from tldw_chatbook.Research_Workspace.studio_deck import DeckMedia

    with device(tmp_path) as (text, store):
        wid = parent(text, ident())
        text.select()
        sync = files_owner(text)
        sync.select()
        saved = save(store, wid)
        saved = DeckMedia(store, wid, saved).link(
            0, file_name="Map.png", file_bytes=IMAGE
        )
        [uid] = sync.local_page("")
        request = sync.outgoing(uid)
        original = sync.outgoing_files(request)
        saved = DeckMedia(store, wid, saved).link(
            1, file_name="Talk.wav", file_bytes=audio(4)
        )
    with device(tmp_path) as (text, store):
        reopened = files_owner(text)
        assert reopened.outgoing(uid) == request
        assert reopened.outgoing_files(request) == original
        assert DeckMedia(store, wid, saved).read(1, 0) == audio(4)
        assert len(json.loads(original)["assets"]) == 1
        assert (
            len(
                json.loads(
                    store.read_file(wid, saved.id, expected_version=saved.version)
                )["assets"]
            )
            == 2
        )
