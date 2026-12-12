"""Restore across local saves, offline transfer and history-aware retries."""

from base64 import b64decode
from copy import deepcopy
from types import SimpleNamespace

import pytest

from tldw_chatbook.Sync_Interop import research_studio_transfer as transfer
from tldw_chatbook.Sync_Interop.reading_contract import ReadingBookmarkHold
from tldw_chatbook.Sync_Interop.research_studio_contract import validate_record
from tldw_chatbook.Sync_Interop.research_studio_files import describe_file

from .test_research_studio_files import audio, files_owner, save
from .test_research_studio_sync import device, ident, snapshot


def test_history_is_validated_as_part_of_the_same_snapshot():
    record = snapshot(ident())
    first = dict(record["artifact"], content="Old")
    valid = dict(record, history=[first])
    assert validate_record(valid) == valid
    for bad in (
        [],
        None,
        [first, first],
        [record["artifact"]],
        [dict(first, artifact_type="report")],
        [dict(first, history=[first])],
        [dict(first, data={"deckId": 2})],
    ):
        with pytest.raises(ValueError):
            validate_record(dict(record, history=bad))
    with pytest.raises(ValueError):
        validate_record(dict(valid, deleted=True, artifact=None))


def test_history_cannot_switch_a_saved_pdf_to_an_embedded_project(tmp_path):
    ws = ident()
    with device(tmp_path, ws) as (text, store):
        owner = files_owner(text)
        owner.select()
        wid = text.registry.list_workspaces()[0].workspace_id
        pdf = b"%PDF-1.6"
        saved = store.create(
            wid,
            artifact_type="slides",
            title="Walk",
            file_name="Walk.pdf",
            file_bytes=pdf,
        )
        (uid,) = owner.local_page("")
        owner.acknowledge(owner.outgoing(uid), "first")
        deck = b'{"title":"Walk","slides":[{"content":"Trip"}]}'
        record = dict(
            snapshot(
                ws,
                artifact_type="slides",
                file=describe_file("slides", "Walk.json", deck),
            ),
            v=2,
        )
        assert (
            owner.apply(uid, "second", record, files=deck, lineage=("first", True))
            == "held"
        )
        assert store.read_file(wid, saved.id, expected_version=1) == pdf
        with pytest.raises(ValueError):
            store.update(
                wid,
                saved.id,
                expected_version=1,
                file_name="Walk.json",
                file_bytes=deck,
            )


def test_file_history_counts_distinct_bytes_and_rolls_back_overflow(
    tmp_path, monkeypatch
):
    from tldw_chatbook.Sync_Interop import research_studio_files as files

    monkeypatch.setattr(files, "MAX_FILE_BYTES", len(audio()))
    with device(tmp_path, ident()) as (text, store):
        wid = text.registry.list_workspaces()[0].workspace_id
        card = save(store, wid)
        for revision, sample in enumerate((1, 0), 1):
            saved = store.update(
                wid,
                card.id,
                expected_version=revision,
                file_name="again.wav",
                file_bytes=audio(sample),
            )
        with pytest.raises(ValueError):
            store.update(
                wid,
                card.id,
                expected_version=3,
                file_name="third.wav",
                file_bytes=audio(2),
            )
        assert store.get(wid, card.id) == saved
        assert len(store.versions(wid, card.id, expected_version=3)) == 3
        restored = store.restore_version(wid, card.id, 2, expected_version=3)
        assert store.read_file(
            wid, card.id, expected_version=restored.version
        ) == audio(1)


def test_saved_quiz_versions_are_pinned_and_survive_restart(tmp_path):
    ws = ident()
    with device(tmp_path, ws) as (owner, store):
        wid = owner.registry.list_workspaces()[0].workspace_id
        first = {
            "questions": [
                {
                    "question": "Capital?",
                    "options": ["A", "B"],
                    "answer": "A",
                    "explanation": "Reason",
                }
            ]
        }
        card = store.create(
            wid, artifact_type="quiz", title="Study", content="Q1", data=first
        )
        store.update(
            wid,
            card.id,
            expected_version=1,
            content="Q2",
            data={"questions": [{"question": "2?", "answer": "Two"}]},
        )
        store.update(wid, card.id, expected_version=2, title="Study")
        (uid,) = owner.local_page("")
        write = owner.outgoing(uid)
        assert write["record"]["history"][0]["data"] == first
    with device(tmp_path) as (owner, store):
        versions = store.versions(wid, card.id, expected_version=3)
        assert [v.content for v in versions] == ["Q1", "Q2"]
        assert versions[0].data == first
        for number in (0, True, 2, 3, -1):
            with pytest.raises(ValueError):
                store.restore_version(wid, card.id, number, expected_version=3)
        restored = store.restore_version(wid, card.id, 1, expected_version=3)
        assert (
            restored.id == card.id and restored.data == first and restored.version == 4
        )
        with pytest.raises(ValueError):
            store.restore_version(wid, card.id, 1, expected_version=3)
        assert owner.outgoing(uid) == write
        owner.acknowledge(write, "first")
        assert [v["content"] for v in owner.outgoing(uid)["record"]["history"]] == [
            "Q1",
            "Q2",
        ]


@pytest.mark.asyncio
async def test_replay_multiple_originals_and_restore_after_offline_apply(tmp_path):
    ws = ident()
    (tmp_path / "sender").mkdir()
    (tmp_path / "receiver").mkdir()
    with device(tmp_path / "sender", ws) as (text, store):
        wid = text.registry.list_workspaces()[0].workspace_id
        owner = files_owner(text)
        owner.select()
        saved = save(store, wid)
        next_file = audio(2, frames=transfer.CHUNK_BYTES + 100)
        store.update(
            wid, saved.id, expected_version=1, file_name="new.wav", file_bytes=next_file
        )
        store.update(wid, saved.id, expected_version=2, content="New script")
        (uid,) = owner.local_page("")
        request = owner.outgoing(uid)
        record = request["record"]
        assert len(record["history"]) == 2
        digest = record["history"][0]["file"]["sha256"]
        parts = {}

        async def send(method, path, *, json):
            if path.endswith("/upload"):
                assert len(json["descriptor"]["originals"]) == 2
                parts[json["index"]] = json["data_base64"]
                return {"ok": True}
            return {"data_base64": parts[json["index"]]}

        store.delete(wid, saved.id, expected_version=3)
        transport = SimpleNamespace(request=send)
        await transfer.upload_files(owner, transport, {}, request, lambda: None)
        assert len(parts) == 3 and b64decode(parts[2]) == audio()
        originals = await transfer.download_files(
            transport, {}, uid, "next", record, lambda: None
        )
        owner.acknowledge(request, "next")
        with owner.db.connection() as conn:
            assert not conn.execute(
                "SELECT 1 FROM research_studio_file_bytes"
            ).fetchone()
    with device(tmp_path / "receiver", ws) as (text, store):
        wid = text.registry.list_workspaces()[0].workspace_id
        owner = files_owner(text)
        owner.select()
        corrupt = deepcopy(originals)
        corrupt[digest] = audio(1)
        with pytest.raises(ReadingBookmarkHold):
            owner.apply(uid, "next", record, files=corrupt)
        assert store.list(wid)[1] == 0 and owner.acknowledged_head(uid) is None
        assert owner.apply(uid, "next", record, files=originals) == "applied"
        assert owner.outgoing(uid) is None
        (card,) = store.list(wid)[0]
    with device(tmp_path / "receiver") as (_, store):
        restored = store.restore_version(wid, card.id, 1, expected_version=card.version)
        assert (
            store.read_file(wid, card.id, expected_version=restored.version) == audio()
        )
        versions = store.versions(wid, card.id, expected_version=restored.version)
        assert len(versions) == 4 and versions[2].content == "New script"


@pytest.mark.parametrize(
    ("kind", "fields", "invalid"),
    [
        ("timeline", {}, {"events": [{"id": "opaque"}]}),
        (
            "mindmap",
            {"mermaid": "mindmap\n  root((Stone))"},
            {"mermaid": {"url": "private"}},
        ),
        (
            "data_table",
            {"table": {"headers": ["Sample", "Colour"], "rows": [["Stone", "Black"]]}},
            {"table": {"headers": ["One"], "rows": [["One", "Two"]]}},
        ),
    ],
)
def test_complete_text_history_is_passive_and_kind_specific(kind, fields, invalid):
    record = snapshot(ident())
    item = record["artifact"]
    item.update(artifact_type=kind, data=fields)
    record["history"] = [{**item, "title": "Earlier"}]
    assert validate_record(record) == record
    for bad in (
        invalid,
        {"mermaid": "mindmap"} if kind != "mindmap" else {"table": {}},
        {"taskId": 2},
    ):
        record["history"][0]["data"] = bad
        with pytest.raises(ValueError):
            validate_record(record)
