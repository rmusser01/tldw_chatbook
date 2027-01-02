"""Workspace exports follow Copy policy and use only exact Local owner content."""

from io import BytesIO
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from Tests.Research_Workspace.test_local_studio import local_studio as local_studio
from tldw_chatbook.Research_Workspace.contracts import (
    BoundedPageResult,
    QualifiedWorkspaceRef,
)
from tldw_chatbook.Research_Workspace.quick_notes import ResearchQuickNote
from tldw_chatbook.Research_Workspace.workspace_export import prepare_workspace_export
from tldw_chatbook.Workspaces.models import WorkspaceTransferPolicy


class _LocalOwner:
    ref = QualifiedWorkspaceRef("local", "reading-group")

    def __init__(self):
        self.notes = tuple(
            ResearchQuickNote(self.ref, note_id, f"Title {note_id}", content, 2)
            for note_id, content in (
                ("reviewed", "Reviewed notes"),
                ("metadata", "Metadata-only body"),
                ("private", "Device-only body"),
            )
        )
        self.reads = []
        self.policy = {
            "reviewed": WorkspaceTransferPolicy.COPY,
            "metadata": WorkspaceTransferPolicy.METADATA_ONLY,
            "private": WorkspaceTransferPolicy.LOCAL_ONLY,
        }

    async def list_sources(self, *args, **kwargs):
        return BoundedPageResult((), 100, 0, 0, False)

    async def list_notes(self, ref, _request):
        assert ref == self.ref
        return BoundedPageResult(self.notes, 100, 0, 3, False)

    async def list_outputs(self, ref, **kwargs):
        assert ref == self.ref
        return BoundedPageResult((), 100, 0, 0, False)

    async def get_note(self, ref, note_id):
        assert ref == self.ref
        self.reads.append(note_id)
        return next(note for note in self.notes if note.note_id == note_id)

    def get_item_memberships(self, item_type, owner_id):
        assert item_type == "note"
        return [
            SimpleNamespace(
                workspace_id=self.ref.workspace_id,
                role="note",
                transfer_policy=self.policy[owner_id],
            )
        ]


@pytest.mark.asyncio
async def test_export_freezes_publication_and_excludes_device_only_records():
    owner = _LocalOwner()
    prepared = await prepare_workspace_export(owner.ref, owner, owner, chatbooks=None)
    assert owner.reads == ["reviewed"]
    assert prepared.content_count == 1
    with ZipFile(BytesIO(prepared.bundle_bytes())) as archive:
        assert archive.namelist() == ["manifest.md", "items/1-note.md"]
        assert b"Reviewed notes" in archive.read("items/1-note.md")
        payload = archive.read("manifest.md")
        assert b"Metadata only" in payload
        assert b"Omit" in payload
        assert b"Device-only body" not in payload
        assert b"Title private" not in payload and b"private" not in payload

    owner.policy["reviewed"] = WorkspaceTransferPolicy.LOCAL_ONLY
    with pytest.raises(ValueError, match="policy changed"):
        await prepared.confirm_current_policy(owner)


@pytest.mark.asyncio
async def test_export_sanitizes_control_characters_in_titles_for_reimport(tmp_path):
    from tldw_chatbook.Research_Workspace.workspace_import import (
        read_workspace_bundle,
    )

    owner = _LocalOwner()
    owner.notes = (
        ResearchQuickNote(owner.ref, "reviewed", "Line 1\nLine 2\tTitle", "Body text", 2),
    )
    prepared = await prepare_workspace_export(owner.ref, owner, owner, chatbooks=None)
    bundle = tmp_path / "export.zip"
    bundle.write_bytes(prepared.bundle_bytes())
    imported = read_workspace_bundle(bundle)
    assert len(imported.items) == 1
    assert imported.items[0].title == "Line 1 Line 2 Title"
    assert imported.items[0].body == "Body text"


@pytest.mark.asyncio
async def test_import_rejects_decompressed_zip_bomb_even_with_spoofed_header(
    tmp_path, monkeypatch
):
    import copy

    from tldw_chatbook.Research_Workspace import workspace_import

    owner = _LocalOwner()
    owner.notes = (
        ResearchQuickNote(owner.ref, "reviewed", "Bomb Title", "A" * 4096, 2),
    )
    prepared = await prepare_workspace_export(owner.ref, owner, owner, chatbooks=None)
    bundle = tmp_path / "bomb.zip"
    bundle.write_bytes(prepared.bundle_bytes())
    monkeypatch.setattr(workspace_import, "_MAX_BYTES", 512)
    orig_infolist = ZipFile.infolist

    def spoofed_infolist(self):
        spoofed = []
        for info in orig_infolist(self):
            cloned = copy.copy(info)
            cloned.file_size = 10
            spoofed.append(cloned)
        return spoofed

    monkeypatch.setattr(ZipFile, "infolist", spoofed_infolist)
    with pytest.raises(ValueError, match="32 MiB"):
        workspace_import.read_workspace_bundle(bundle)


@pytest.mark.asyncio
async def test_play_voice_preview_rejects_invalid_audio_format():
    from tldw_chatbook.UI.Research_Workspace_Modules.studio_dialogs import (
        play_voice_preview,
    )

    with pytest.raises(ValueError, match="Unsupported preview audio format"):
        await play_voice_preview(b"RIFF", "../evil")


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_exported_report_survives_two_round_trips_beside_unsupported_outputs(
    local_studio, tmp_path
):
    from dataclasses import replace

    from Tests.Research_Workspace.test_studio_generation import request
    from tldw_chatbook.Research_Workspace.studio_generation import (
        StudioGeneratedOutput,
    )
    from tldw_chatbook.Research_Workspace.workspace_import import (
        publish_workspace_bundle,
        read_workspace_bundle,
    )

    studio, registry, books = (
        local_studio.adapter,
        local_studio.registry,
        local_studio.artifacts,
    )

    class Port(_LocalOwner):
        async def list_notes(self, ref, _request):
            return BoundedPageResult((), 100, 0, 0, False)

        async def list_outputs(self, ref, **kwargs):
            return await studio.list_outputs(ref, **kwargs)

    port, turn = Port(), request("report")
    await studio.save(turn, StudioGeneratedOutput("complete", text="Report body"))
    await studio.save(
        replace(turn, operation_id="brief", output_kind="executive_brief"),
        StudioGeneratedOutput("complete", text="## Brief\nBody"),
    )
    exported = await prepare_workspace_export(
        turn.workspace, port, registry, chatbooks=books
    )
    assert exported.content_count == 1 and len(exported.entries) == 2
    assert b"Blocked (export unsupported)" in ZipFile(
        BytesIO(exported.bundle_bytes())
    ).read("manifest.md")

    bundle = tmp_path / "export.zip"
    bundle.write_bytes(exported.bundle_bytes())
    reviewed = read_workspace_bundle(bundle)
    ref = await publish_workspace_bundle(reviewed, "Imported", port, registry, books)
    [output] = (await studio.list_outputs(ref)).items
    record = await studio.resolve_output(output)
    assert record["metadata"]["content"] == "Report body"
    again = await prepare_workspace_export(ref, port, registry, chatbooks=books)
    assert again.content_count == 1

    await books.update_chatbook(
        output.owner_id, metadata={**record["metadata"], "content": "Edited"}
    )
    assert (
        await publish_workspace_bundle(reviewed, "Imported", port, registry, books)
        == ref
    )
    [kept] = (await studio.list_outputs(ref)).items
    assert (await studio.resolve_output(kept))["metadata"]["content"] == "Edited"


@pytest.mark.asyncio
async def test_export_writes_no_bundle_that_import_would_refuse(tmp_path):
    from tldw_chatbook.Research_Workspace.workspace_import import (
        read_workspace_bundle,
    )

    class Port(_LocalOwner):
        def __init__(self, count):
            super().__init__()
            self.notes = tuple(
                ResearchQuickNote(self.ref, f"n{index}", "Title", "Body", 1)
                for index in range(count)
            )
            self.policy = {
                note.note_id: WorkspaceTransferPolicy.COPY for note in self.notes
            }

        async def list_notes(self, ref, request):
            page = self.notes[request.offset : request.offset + 100]
            end = request.offset + len(page)
            return BoundedPageResult(
                page, 100, request.offset, len(self.notes), end < len(self.notes)
            )

    port = Port(1023)
    prepared = await prepare_workspace_export(port.ref, port, port, chatbooks=None)
    bundle = tmp_path / "full.zip"
    bundle.write_bytes(prepared.bundle_bytes())
    assert len(read_workspace_bundle(bundle).items) == 1023

    port = Port(1024)
    with pytest.raises(ValueError, match="at most 1,023"):
        await prepare_workspace_export(port.ref, port, port, chatbooks=None)


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_a_bundle_keeps_the_kind_of_each_artifact(local_studio, tmp_path):
    from Tests.Research_Workspace.test_studio_generation import request
    from tldw_chatbook.Research_Workspace.studio_generation import (
        StudioGeneratedOutput,
    )
    from tldw_chatbook.Research_Workspace.workspace_import import (
        publish_workspace_bundle,
        read_workspace_bundle,
    )

    class Port(_LocalOwner):
        async def list_notes(self, ref, _request):
            return BoundedPageResult((), 100, 0, 0, False)

        async def list_outputs(self, ref, **kwargs):
            return await local_studio.adapter.list_outputs(ref, **kwargs)

    port, turn = Port(), request("summary")
    await local_studio.adapter.save(
        turn, StudioGeneratedOutput("complete", text="Short body")
    )
    exported = await prepare_workspace_export(
        turn.workspace, port, local_studio.registry, chatbooks=local_studio.artifacts
    )
    bundle = tmp_path / "export.zip"
    bundle.write_bytes(exported.bundle_bytes())
    ref = await publish_workspace_bundle(
        read_workspace_bundle(bundle),
        "Imported",
        port,
        local_studio.registry,
        local_studio.artifacts,
    )
    [link] = local_studio.registry.list_workspace_memberships(ref.workspace_id)
    record = await local_studio.artifacts.get_chatbook(link.item_id)
    assert record["metadata"]["artifact_kind"] == "summary"
