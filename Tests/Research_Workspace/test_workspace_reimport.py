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
    WorkspaceImportOutcome,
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


@pytest.mark.parametrize("change", ["edit", "delete", "unlink"])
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
    elif change == "delete":
        await adapter.delete_note(ref, note.note_id, expected_version=note.version)
    else:
        assert registry.unlink_membership(
            ref.workspace_id, item_type="note", item_id=note.note_id, role="note"
        )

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


async def test_importing_again_reports_what_it_kept(local_studio):
    registry, chatbooks = local_studio.registry, local_studio.artifacts
    prepared = PreparedWorkspaceImport(
        "b" * 64,
        tuple(
            WorkspaceBundleItem(f"items/{index}-artifact.md", "artifact", name, "body")
            for index, name in enumerate(("One", "Two"), start=1)
        ),
    )

    async def publish(name):
        outcome = WorkspaceImportOutcome()
        await publish_workspace_bundle(
            prepared, name, None, registry, chatbooks, outcome=outcome
        )
        return outcome

    first = await publish("Reading")
    assert (first.name, first.already_existed, first.left_alone) == (
        "Reading",
        False,
        0,
    )
    saved = (await chatbooks.list_chatbooks())[0]
    await chatbooks.update_chatbook(saved["id"], name="Renamed")
    again = await publish("Another name")
    assert (again.name, again.already_existed, again.left_alone) == ("Reading", True, 1)


async def test_importing_again_does_not_bring_back_removed_artifacts(local_studio):
    registry, chatbooks = local_studio.registry, local_studio.artifacts
    prepared = PreparedWorkspaceImport(
        "d" * 64,
        tuple(
            WorkspaceBundleItem(f"items/{index}-artifact.md", "artifact", name, "body")
            for index, name in enumerate(("One", "Two", "Three"), start=1)
        ),
    )
    ref = await publish_workspace_bundle(prepared, "Reading", None, registry, chatbooks)
    deleted, unlinked, kept = await chatbooks.list_chatbooks()
    # Library deletes the artifact and leaves its link; Studio removes both.
    await chatbooks.delete_chatbook(deleted["id"])
    assert registry.unlink_membership(
        ref.workspace_id,
        item_type="chatbook",
        item_id=str(unlinked["id"]),
        role="output",
    )

    for _ in range(2):
        outcome = WorkspaceImportOutcome()
        await publish_workspace_bundle(
            prepared, "Reading", None, registry, chatbooks, outcome=outcome
        )
        assert outcome.left_alone == 2
        rows = await chatbooks.list_chatbooks()
        assert [row["name"] for row in rows] == ["Two", "Three"]
        assert not registry.get_item_memberships("chatbook", str(unlinked["id"]))
        assert registry.get_item_memberships("chatbook", str(kept["id"]))


async def test_import_writes_artifacts_away_from_the_event_loop(
    local_studio, monkeypatch
):
    import threading

    chatbooks, threads = local_studio.artifacts, []
    create = chatbooks.create_chatbook

    async def observed(**kwargs):
        threads.append(threading.get_ident())
        return await create(**kwargs)

    monkeypatch.setattr(chatbooks, "create_chatbook", observed)
    prepared = PreparedWorkspaceImport(
        "c" * 64,
        (WorkspaceBundleItem("items/1-artifact.md", "artifact", "One", "body"),),
    )
    await publish_workspace_bundle(
        prepared, "Reading", None, local_studio.registry, chatbooks
    )
    assert threads and threading.get_ident() not in threads
