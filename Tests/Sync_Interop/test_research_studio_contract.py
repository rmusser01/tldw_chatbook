"""Validate the same Studio snapshot in both products."""

from uuid import uuid4

import pytest


def sample(**changes):
    return dict(
        dict(
            artifact_type="summary",
            title="Survey",
            content="Granite 🪨\n",
            content_type="text/markdown",
            preview_text=None,
            summary=None,
            source_ids=[],
            metadata={},
            data={},
        ),
        **changes,
    )


def test_source_roundtrip_rebinds_association_and_per_question_media():
    from tldw_chatbook.Sync_Interop.research_studio_contract import (
        validate_record,
        translate,
    )

    workspace, source, media = [str(uuid4()) for _ in range(3)]
    question = dict(
        question="Rock?",
        options=["Granite", "Shale"],
        answer="Granite",
        sourceMediaId=5,
        explanation="Grains",
    )
    native = sample(
        artifact_type="quiz",
        source_ids=["local"],
        data=dict(questions=[question], sourceMediaIds=[5]),
        metadata=dict(
            sourceDetails=[dict(title="Survey")],
            sourceCoverage=dict(
                selectedSourceIds=["local"],
                usableSources=[dict(sourceId="local", mediaId=5)],
                skippedSources=[],
                truncatedSources=[],
                minimumUsableSourcesMet=True,
            ),
        ),
    )
    wire = translate(native, {"local": (5, source, media)}, to_wire=True)
    assert wire["data"]["questions"][0]["sourceMediaId"] == media
    assert wire["metadata"]["sourceCoverage"]["selectedSourceIds"] == [source]
    validate_record(dict(v=1, workspace_id=workspace, deleted=False, artifact=wire))
    assert translate(wire, {"local": (5, source, media)}, to_wire=False) == native
    peer = translate(wire, {"remote": (29, source, media)}, to_wire=False)
    assert (
        peer["source_ids"] == ["remote"]
        and peer["data"]["questions"][0]["sourceMediaId"] == 29
    )
    assert peer["metadata"]["sourceCoverage"]["usableSources"] == [
        dict(sourceId="remote", mediaId=29)
    ]
    with pytest.raises(ValueError):
        translate(wire, {"remote": (29, str(uuid4()), media)}, to_wire=False)
    with pytest.raises(ValueError):
        translate(wire, {"remote": (29, source, str(uuid4()))}, to_wire=False)


@pytest.mark.parametrize(
    "changes",
    [
        dict(artifact_type="audio_overview"),
        dict(content=""),
        dict(content="x" * 4194304),
        dict(data={"questions": []}),
        dict(artifact_type="flashcards", data={"flashcards": [{"front": "a"}]}),
        dict(
            artifact_type="quiz",
            data={"questions": [dict(question="?", answer="a", options="ab")]},
        ),
        dict(metadata={"credentials": "no"}),
        dict(data={"sourceMediaIds": [7]}),
        dict(source_ids=[dict(id="1", media_id="2")]),
        dict(content_type="text/html"),
        dict(owner_id="other"),
    ],
)
def test_invalid_output_cannot_travel(changes):
    from tldw_chatbook.Sync_Interop.research_studio_contract import validate_record

    workspace = str(uuid4())
    valid = dict(v=1, workspace_id=workspace, deleted=False, artifact=sample())
    assert validate_record(valid) == valid
    assert validate_record(dict(valid, deleted=True, artifact=None))["deleted"]
    for bad in (
        dict(valid, deleted=True),
        dict(valid, v=True),
        dict(valid, artifact=sample(**changes)),
    ):
        with pytest.raises(ValueError):
            validate_record(bad)


def test_local_source_requires_accepted_membership_and_media(tmp_path, monkeypatch):
    from Tests.Workspaces.test_research_source_sync import (
        admit_media,
        device,
        enroll,
        uid,
    )
    from tldw_chatbook.Workspaces.research_studio_sources import to_wire, from_wire

    workspace, media = uid(), uid()
    with device(tmp_path) as owner:
        native = enroll(owner, workspace)
        local = admit_media(owner.media_db, media)
        member = owner.registry.link_membership(
            native, item_type="media", item_id=local
        )
        snapshot = sample(
            source_ids=[member.membership_id], data=dict(sourceMediaIds=[int(local)])
        )
        outgoing = owner.outgoing(workspace)
        with owner.db.transaction() as conn, pytest.raises(ValueError):
            to_wire(conn, workspace, snapshot)
        owner.acknowledge(outgoing, "head")
        with owner.db.transaction() as conn:
            wire = to_wire(conn, workspace, snapshot)
            assert wire["source_ids"] == outgoing["record"]["sources"]
            assert from_wire(conn, workspace, wire) == snapshot

            # A long history uses one acknowledged workspace read per direction,
            # even when only a prior version still has references.
            from unittest.mock import Mock
            from tldw_chatbook.Workspaces import research_studio_sources as sources

            lookup = Mock(wraps=sources._links)
            monkeypatch.setattr(sources, "_links", lookup)
            current = sample(source_ids=[], data={})
            versions = [current, snapshot, dict(snapshot, title="Edited")]
            portable = sources.translate_versions(
                conn, workspace, versions, to_wire=True
            )
            assert portable[1] == wire
            assert lookup.call_count == 1
            assert (
                sources.translate_versions(conn, workspace, portable, to_wire=False)
                == versions
            )
            assert lookup.call_count == 2
