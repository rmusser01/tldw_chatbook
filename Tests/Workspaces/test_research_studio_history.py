"""Local project history survives unlink, restore and offline reopen."""

import base64
import json

import pytest

from tldw_chatbook.Research_Workspace.studio_deck import DeckMedia, DeckProject
from tldw_chatbook.Sync_Interop.research_studio_deck import read_deck

from .test_research_studio_deck import DECK, IMAGE, save
from .test_research_studio_files import audio
from .test_research_studio_sync import device, ident, parent


def test_restore_earlier_deck_then_recover_intervening_edits_offline(tmp_path):
    with device(tmp_path) as (text, store):
        wid = parent(text, ident())
        card = save(store, wid)
        card = DeckMedia(store, wid, card).link(
            0, file_name="map.png", file_bytes=IMAGE
        )
        card = DeckMedia(store, wid, card).link(
            0, file_name="talk.wav", file_bytes=audio(1)
        )
        old = DeckProject(store, wid, card)
        original = old.read()
        card = old.move(0, 1)
        card = DeckProject(store, wid, card).remove(1)
        latest = DeckProject(store, wid, card)
        assert [v["number"] for v in latest.versions()] == [1, 2, 3, 4, 5]
        assert latest.versions()[2] == {
            "number": 3,
            "title": "Survey",
            "slide_count": 2,
            "first_slide": "Start",
        }
        assert latest.read(3) == original
        assert latest.read(5) == latest.read()
        for bad in [0, -1, 6, True, 1.5, None]:
            with pytest.raises(ValueError):
                latest.restore(bad)
        with pytest.raises(ValueError, match="changed"):
            old.restore(1)
        assert store.get(wid, card.id) == card
        copy = store.read_file(
            wid, card.id, expected_version=card.version, current_only=True
        )
        assert json.loads(copy) == {
            "title": "Survey",
            "slides": [{**DECK["slides"][1], "order": 0}],
        }
        card = latest.restore(3)

    with device(tmp_path) as (_, store):
        reopened = DeckProject(store, wid, store.get(wid, card.id))
        assert len(reopened.versions()) == 6
        assert reopened.read() == original
        assert DeckMedia(store, wid, card).read(0, 0) == IMAGE
        assert DeckMedia(store, wid, card).read(0, 1) == audio(1)
        data = store.read_file(wid, card.id, expected_version=card.version)
        for media in (IMAGE, audio(1)):
            assert data.count(base64.b64encode(media)) == 1
        assert "assets" not in read_deck(data)["history"]
        saved = reopened.restore(5)
        project = DeckProject(store, wid, saved)
        assert project.read() == project.read(5)
        assert project.read(6) == original
        assert len(project.versions()) == 7


def test_history_cannot_be_rewritten_or_silently_evicted(tmp_path, monkeypatch):
    from tldw_chatbook.Sync_Interop import research_studio_deck as contract

    with device(tmp_path) as (text, store):
        wid = parent(text, ident())
        card = save(store, wid)
        card = DeckProject(store, wid, card).move(1, 0)

        def replace(deck):
            return store.update(
                wid,
                card.id,
                expected_version=card.version,
                file_name="Walk.json",
                file_bytes=json.dumps(deck).encode(),
            )

        data = store.read_file(wid, card.id, expected_version=card.version)
        changed = json.loads(data)
        assert changed["history"]["versions"] == [DECK]
        changed["history"]["versions"][0]["title"] = "unrelated"
        with pytest.raises(ValueError):
            replace(changed)
        with pytest.raises(ValueError):
            store.update(
                wid,
                card.id,
                expected_version=card.version,
                file_name="Walk.pdf",
                file_bytes=b"%PDF-1.4",
            )
        monkeypatch.setattr(contract, "_MAX_STRUCTURE", len(data) + 25)
        with pytest.raises(ValueError):
            replace(DECK)
        assert store.get(wid, card.id) == card
        assert store.read_file(wid, card.id, expected_version=card.version) == data


@pytest.mark.parametrize(
    "history",
    [
        {},
        {"versions": []},
        {"versions": [[]]},
        {"versions": [dict(DECK, history={})]},
        {"versions": [dict(DECK, assets={})]},
        {"versions": [DECK], "assets": {}},
        {"versions": [DECK], "unknown": True},
        {
            "versions": [
                {
                    "title": "Missing",
                    "slides": [
                        {
                            "content": "x",
                            "metadata": {
                                "images": [{"asset_ref": "sha256:" + "0" * 64}]
                            },
                        }
                    ],
                }
            ]
        },
    ],
)
def test_invalid_prior_versions_cannot_be_smuggled_into_current_deck(history):
    with pytest.raises(ValueError):
        read_deck(json.dumps(dict(DECK, history=history)).encode())


def test_restore_utf8_snapshot_that_would_overflow_if_ascii_escaped(
    tmp_path, monkeypatch
):
    from tldw_chatbook.Sync_Interop import research_studio_deck as contract

    # The uploaded snapshot and restored project fit in UTF-8. Re-escaping
    # every character as JSON surrogate pairs would make the restore fail.
    first = {"title": "川", "slides": [{"content": "🌲" * 120}]}
    restored_file = dict(first, history={"versions": [first, DECK]})
    budget = len(
        json.dumps(restored_file, ensure_ascii=False, separators=(",", ":")).encode()
    )
    assert len(json.dumps(first).encode()) > budget
    monkeypatch.setattr(contract, "_MAX_STRUCTURE", budget)
    with device(tmp_path) as (text, store):
        wid = parent(text, ident())
        card = store.create(
            wid,
            title="Trip",
            artifact_type="slides",
            file_name="Trip.json",
            file_bytes=json.dumps(first, ensure_ascii=False).encode(),
        )
        edited = store.update(
            wid,
            card.id,
            expected_version=card.version,
            file_name="Trip.json",
            file_bytes=json.dumps(DECK).encode(),
        )
        restored = DeckProject(store, wid, edited).restore(1)
        project = DeckProject(store, wid, restored)
        assert project.read() == project.read(1)
        assert len(project.versions()) == 3
