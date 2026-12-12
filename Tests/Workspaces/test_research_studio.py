"""Native Studio saves, workspace scope and optimistic writes."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest

from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
from tldw_chatbook.Workspaces.models import DEFAULT_WORKSPACE_ID, WorkspaceAuthority
from tldw_chatbook.Workspaces.registry_service import LocalWorkspaceRegistryService


def test_studio_keeps_structured_data_on_reopen_and_checks_editor_version(tmp_path):
    from tldw_chatbook.Workspaces.research_studio import ResearchStudioStore

    path = tmp_path / "workspace.sqlite"
    with closing(WorkspaceDB(path)) as db:
        registry = LocalWorkspaceRegistryService(db)
        registry.create_workspace(workspace_id="local", name="Research")
        registry.create_workspace(workspace_id="other", name="Elsewhere")
        source = registry.link_membership("local", item_type="media", item_id="42")
        store = ResearchStudioStore(registry)
        saved = store.create(
            "local",
            artifact_type="flashcards",
            title="Study",
            content="# One\n\n1",
            source_ids=(source.membership_id,),
            data={"flashcards": [{"front": "One", "back": "1"}]},
            preview_text="One",
            summary="Numbers",
        )
        assert saved.version == 1
        assert store.get("other", saved.id) is None
        with pytest.raises(ValueError):
            store.update("other", saved.id, expected_version=1, title="Wrong owner")
        with pytest.raises(ValueError):
            store.delete("other", saved.id, expected_version=1)
        assert store.list("other") == ((), 0)
        with ThreadPoolExecutor(max_workers=1) as pool:
            edited = pool.submit(
                store.update,
                "local",
                saved.id,
                expected_version=1,
                title="New",
                summary=None,
            ).result()
        assert edited.version == 2
        with pytest.raises(ValueError):
            store.update("local", saved.id, expected_version=1, content="Stale")
        with pytest.raises(ValueError):
            store.delete("local", saved.id, expected_version=1)
    with closing(WorkspaceDB(path)) as db:
        store = ResearchStudioStore(LocalWorkspaceRegistryService(db))
        item = store.get("local", saved.id)
        assert item == edited
        assert item.title == "New" and item.summary is None
        assert item.preview_text == "One" and item.content == "# One\n\n1"
        assert item.source_ids == (source.membership_id,)
        assert item.data == {"flashcards": [{"front": "One", "back": "1"}]}
        assert item.created_at == saved.created_at
        assert store.list("local") == ((edited,), 1)
        store.delete("local", saved.id, expected_version=2)
        assert store.get("local", saved.id) is None
        assert store.list("local") == ((), 0)
        with pytest.raises(ValueError):
            store.update("local", saved.id, expected_version=3, content="Resurrected")
        assert store.registry.list_workspace_media_source_ids("local") == ("42",)


def test_studio_requires_local_named_workspace_and_matching_source_memberships(
    tmp_path,
):
    from tldw_chatbook.Workspaces.research_studio import ResearchStudioStore

    with closing(WorkspaceDB(tmp_path / "workspace.sqlite")) as db:
        registry = LocalWorkspaceRegistryService(db)
        registry.ensure_default_workspace()
        registry.create_workspace(workspace_id="left", name="Left")
        registry.create_workspace(workspace_id="right", name="Right")
        registry.create_workspace(
            workspace_id="remote",
            name="Remote",
            authority=WorkspaceAuthority.SERVER_BACKED,
        )
        link = registry.link_membership("left", item_type="media", item_id="22")
        store = ResearchStudioStore(registry)
        report = dict(artifact_type="report", title="Overview", content="Summary")
        for workspace in ("unknown", DEFAULT_WORKSPACE_ID, "remote"):
            with pytest.raises(ValueError):
                store.create(workspace, **report)
        with pytest.raises(ValueError):
            store.create("right", source_ids=[link.membership_id], **report)
        with pytest.raises(ValueError):
            store.create("left", source_ids=["22"], **report)
        with pytest.raises(ValueError):
            store.create(
                "left",
                source_ids=[link.membership_id],
                data={"sourceMediaIds": [99]},
                **report,
            )
        for _ in range(2):
            store.create("left", **report)
        first, count = store.list("left", limit=1)
        second, _ = store.list("left", limit=1, offset=1)
        assert first[0].id != second[0].id and count == 2
        with pytest.raises(ValueError):
            store.update("left", first[0].id, expected_version=True, content="wrong")
        with pytest.raises(ValueError):
            store.update(
                "left", first[0].id, expected_version=1, source_ids=["unknown"]
            )
        assert store.get("left", first[0].id) == first[0]
        registry.archive_workspace("left")
        with pytest.raises(ValueError):
            store.create("left", **report)
