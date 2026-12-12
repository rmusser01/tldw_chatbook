"""Exercise Studio's version-bound chunk exchange without a running home."""

from base64 import b64encode
from types import SimpleNamespace
from uuid import uuid4

import pytest


@pytest.mark.asyncio
async def test_round_trip_multiple_chunks_rejects_same_size_corruption_and_skips_removals():
    from tldw_chatbook.Sync_Interop import research_studio_transfer as transfer
    from tldw_chatbook.Sync_Interop.reading_contract import ReadingBookmarkHold
    from tldw_chatbook.Sync_Interop.research_studio_files import (
        CHUNK_BYTES,
        describe_file,
    )

    data = b"RIFF" + bytes(4) + b"WAVE" + bytes(CHUNK_BYTES)
    file = describe_file("audio_overview", "Original.wav", data)
    artifact = dict(
        artifact_type="audio_overview",
        title="Review",
        content="",
        content_type="text/plain",
        preview_text=None,
        summary=None,
        source_ids=[],
        metadata={},
        data={},
        file=file,
    )
    record = dict(v=2, workspace_id=str(uuid4()), deleted=False, artifact=artifact)
    obj, head = str(uuid4()), str(uuid4())
    request = dict(id=obj, record=record, mutation_id=str(uuid4()), expected_head=None)
    scope = dict(device_id="device", dataset_id="dataset", owner_epoch=str(uuid4()))
    parts = []

    async def send(method, path, *, json):
        assert method == "POST"
        assert (
            dict(scope, workspace_id=record["workspace_id"], id=obj).items()
            <= json.items()
        )
        if path.endswith("/upload"):
            assert (
                json["mutation_id"] == request["mutation_id"]
                and json["descriptor"] == file
            )
            assert json["index"] == len(parts)
            parts.append(json["data_base64"])
            return {"ok": True}
        assert path.endswith("/download") and json["head"] == head
        return {"data_base64": parts[json["index"]]}

    owner = SimpleNamespace(outgoing_files=lambda req: data)
    transport = SimpleNamespace(request=send)

    def check():
        pass

    await transfer.upload_files(owner, transport, scope, request, check)
    assert len(parts) == 2
    assert data == await transfer.download_files(
        transport, scope, obj, head, record, check
    )
    for invalid in (b64encode(b"x" * 12).decode(), "!" * 16, ""):
        parts[-1] = invalid
        with pytest.raises(ReadingBookmarkHold):
            await transfer.download_files(transport, scope, obj, head, record, check)
    record.update(deleted=True, artifact=None)
    assert (
        await transfer.download_files(transport, scope, obj, head, record, check)
        is None
    )
    await transfer.upload_files(owner, transport, scope, request, check)
    assert len(parts) == 2


@pytest.mark.parametrize(
    "changed", ["workspace", "base", "files", "session", "revision", "source"]
)
def test_studio_checks_all_permissions_in_one_fresh_profile_snapshot(changed):
    from dataclasses import replace
    from unittest.mock import Mock

    from tldw_chatbook.Sync_Interop import research_studio_contract as base
    from tldw_chatbook.Sync_Interop import (
        research_studio_files as files,
        workspace_contract as workspace,
    )
    from tldw_chatbook.Sync_Interop.reading_control import (
        ReadingAction,
        ReadingUnavailable,
    )
    from tldw_chatbook.Sync_Interop.research_studio_control import ResearchStudioAction

    current = ReadingAction(
        "home",
        "user",
        None,
        "dataset",
        "revision",
        "device",
        "library",
        "token",
        {"source": "library"},
        files.FEATURE,
    )
    metadata = {
        k: current.selected for k in (files.FEATURE, workspace.FEATURE, base.FEATURE)
    }
    captured = ResearchStudioAction(
        current,
        workspace=replace(current, feature=workspace.FEATURE),
        base=replace(current, feature=base.FEATURE),
    )
    control = SimpleNamespace(_capture_profile=Mock(return_value=(current, metadata)))
    captured.require_current(control)
    control._capture_profile.assert_called_once_with(files.FEATURE)
    if changed in ("workspace", "base"):
        metadata.pop(workspace.FEATURE if changed == "workspace" else base.FEATURE)
    elif changed == "files":
        current = replace(current, selected=None)
    else:
        current = replace(current, **{changed: "new"})
    control._capture_profile.return_value = current, metadata
    with pytest.raises(ReadingUnavailable):
        captured.require_current(control)
    assert control._capture_profile.call_count == 2
