"""Importing the same bundle again, over real SQLite owners."""

from zipfile import ZipFile

import pytest

from Tests.Research_Workspace.test_local_studio import local_studio as local_studio
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
from tldw_chatbook.Notes.Notes_Library import NotesInteropService
from tldw_chatbook.Notes.notes_scope_service import NotesScopeService
from tldw_chatbook.Research_Workspace.local_adapter import LocalResearchWorkspaceAdapter
from tldw_chatbook.Research_Workspace.quick_notes import (
    ResearchNotePageRequest,
    ResearchNoteSaveRequest,
)
from tldw_chatbook.Research_Workspace.workspace_import import (
    PreparedWorkspaceImport,
    WorkspaceBundleItem,
    publish_workspace_bundle,
    read_workspace_bundle,
)
from tldw_chatbook.Workspaces import LocalWorkspaceRegistryService

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


@pytest.fixture
def local_notes(tmp_path):
    folder = tmp_path / "notes"
    folder.mkdir()
    db = CharactersRAGDB(folder / "notes.sqlite", client_id="research-app")
    interop = NotesInteropService(
        base_db_directory=folder, api_client_id="research-app", global_db_to_use=db
    )
    workspaces = WorkspaceDB(tmp_path / "workspaces.sqlite", client_id="research-app")
    registry = LocalWorkspaceRegistryService(workspaces)
    yield (
        LocalResearchWorkspaceAdapter(
            registry,
            notes_scope_service=NotesScopeService(
                local_notes_service=interop, server_service=None, policy_enforcer=None
            ),
            notes_user_id="research-user",
        ),
        registry,
    )
    workspaces.close()
    db.close_connection()


@pytest.mark.parametrize("change", ["edit", "delete"])
async def test_importing_again_keeps_a_changed_note_and_the_notes_list_working(
    local_notes, tmp_path, change
):
    adapter, registry = local_notes
    target = tmp_path / "workspace.zip"
    with ZipFile(target, "w") as archive:
        archive.writestr(
            "manifest.md",
            "# Research workspace bundle\n\nLocal workspace `source`\n\n"
            "- Export content · note `1` · version 1 · `items/1-note.md`\n"
            "- Export content · note `2` · version 1 · `items/2-note.md`\n",
        )
        archive.writestr("items/1-note.md", "# One\n\nBody one\n")
        archive.writestr("items/2-note.md", "# Two\n\nBody two\n")
    prepared = read_workspace_bundle(target)
    ref = await publish_workspace_bundle(prepared, "Imported", adapter, registry, None)
    page = await adapter.list_notes(ref, ResearchNotePageRequest())
    note = next(row for row in page.items if row.title == "One")
    if change == "edit":
        await adapter.save_note(
            ref,
            ResearchNoteSaveRequest(
                note_id=note.note_id,
                title="One",
                content="My edit",
                expected_version=note.version,
            ),
        )
    else:
        await adapter.delete_note(ref, note.note_id, expected_version=note.version)

    for _ in range(2):
        assert (
            await publish_workspace_bundle(
                prepared, "Imported", adapter, registry, None
            )
            == ref
        )
        page = await adapter.list_notes(ref, ResearchNotePageRequest())
        kept = {row.title: row.content for row in page.items}
        assert kept.pop("Two").strip() == "Body two"
        assert kept == ({"One": "My edit"} if change == "edit" else {})


async def test_importing_again_links_an_edited_artifact_that_was_never_linked(
    local_studio, monkeypatch
):
    registry, chatbooks = local_studio.registry, local_studio.artifacts
    prepared = PreparedWorkspaceImport(
        "a" * 64, (WorkspaceBundleItem("items/1-artifact.md", "artifact", "Rep", "body"),)
    )

    def locked(*args, **kwargs):
        raise RuntimeError("database is locked")

    with monkeypatch.context() as patch:
        patch.setattr(registry, "link_membership", locked)
        with pytest.raises(ValueError):
            await publish_workspace_bundle(
                prepared, "Imported", None, registry, chatbooks
            )
    rows = await chatbooks.list_chatbooks()
    [saved] = rows["chatbooks"] if isinstance(rows, dict) else rows
    await chatbooks.update_chatbook(saved["id"], name="Renamed")

    ref = await publish_workspace_bundle(prepared, "Imported", None, registry, chatbooks)

    [link] = registry.get_item_memberships("chatbook", str(saved["id"]))
    assert (link.workspace_id, link.role) == (ref.workspace_id, "output")
    rows = await chatbooks.list_chatbooks()
    [kept] = rows["chatbooks"] if isinstance(rows, dict) else rows
    assert kept["name"] == "Renamed"
