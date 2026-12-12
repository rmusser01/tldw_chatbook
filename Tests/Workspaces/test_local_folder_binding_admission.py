"""Settings and Console share one durable workspace folder admission."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
from tldw_chatbook.Utils.filesystem_identity import capture_directory_chain
from tldw_chatbook.Workspaces.registry_service import (
    LocalWorkspaceRegistryService,
    WorkspaceRegistryServiceError,
)

pytestmark = pytest.mark.bootstrap_profile


def test_console_and_settings_cannot_commit_overlapping_bindings(tmp_path):
    registry = LocalWorkspaceRegistryService(WorkspaceDB(tmp_path / "workspace.sqlite"))
    workspace = registry.create_workspace(workspace_id="reviewed", name="Reviewed")
    directory = tmp_path / "parent" / "child"
    directory.mkdir(parents=True)
    chain = capture_directory_chain(directory)
    ready = Barrier(2)

    def add_from_console():
        ready.wait(timeout=5)
        return registry.pin_reviewed_folder(workspace, chain).binding

    def add_from_settings():
        ready.wait(timeout=5)
        return registry.add_folder_binding(workspace.workspace_id, directory.parent)

    try:
        with ThreadPoolExecutor(max_workers=2) as workers:
            attempts = [
                workers.submit(add_from_console),
                workers.submit(add_from_settings),
            ]
            saved = []
            for attempt in attempts:
                try:
                    saved.append(attempt.result(timeout=8))
                except WorkspaceRegistryServiceError as error:
                    assert "inside" in str(error)
        assert len(saved) == 1
        assert registry.list_folder_bindings(workspace.workspace_id) == tuple(saved)
    finally:
        registry.db.close()


def test_pin_returns_existing_access_and_rejects_a_retired_workspace(tmp_path):
    registry = LocalWorkspaceRegistryService(WorkspaceDB(tmp_path / "workspace.sqlite"))
    workspace = registry.create_workspace(workspace_id="reviewed", name="Reviewed")
    path = tmp_path / "folder"
    path.mkdir()
    chain = capture_directory_chain(path)
    try:
        existing = registry.add_folder_binding(
            workspace.workspace_id, path, allow_write=True
        )
        outcome = registry.pin_reviewed_folder(workspace, chain)
        assert not outcome.inserted
        assert outcome.binding == existing
        assert outcome.binding.metadata["access"] == "rw"
        registry.archive_workspace(workspace.workspace_id)
        with pytest.raises(WorkspaceRegistryServiceError, match="workspace"):
            registry.pin_reviewed_folder(workspace, chain)
    finally:
        registry.db.close()


def test_pin_checks_reviewed_consent_and_stop_before_the_write(tmp_path):
    registry = LocalWorkspaceRegistryService(WorkspaceDB(tmp_path / "workspace.sqlite"))
    workspace = registry.create_workspace(workspace_id="reviewed", name="Reviewed")
    path = tmp_path / "folder"
    path.mkdir()
    chain = capture_directory_chain(path)
    try:
        with pytest.raises(WorkspaceRegistryServiceError, match="turn ended"):
            registry.pin_reviewed_folder(workspace, chain, admit=lambda: False)
        consent = registry.read_change_review_consent(workspace.workspace_id)
        registry.set_change_review_enabled(workspace.workspace_id, True)
        with pytest.raises(
            WorkspaceRegistryServiceError, match="Change Review settings changed"
        ):
            registry.pin_reviewed_folder(workspace, chain, reviewed_consent=consent)
        assert registry.list_folder_bindings(workspace.workspace_id) == ()
    finally:
        registry.db.close()


def test_pin_refuses_renamed_workspace_after_reviewed_name_is_reused(tmp_path):
    registry = LocalWorkspaceRegistryService(WorkspaceDB(tmp_path / "workspace.sqlite"))
    workspace = registry.create_workspace(workspace_id="reviewed", name="Reviewed")
    path = tmp_path / "folder"
    path.mkdir()
    chain = capture_directory_chain(path)
    try:
        renamed = registry.rename_workspace(workspace.workspace_id, "Renamed")
        other = registry.create_workspace(workspace_id="other", name=workspace.name)
        assert renamed.archive_revision == workspace.archive_revision
        with pytest.raises(
            WorkspaceRegistryServiceError, match="workspace name changed"
        ):
            registry.pin_reviewed_folder(workspace, chain)
        assert registry.list_folder_bindings(workspace.workspace_id) == ()
        assert registry.list_folder_bindings(other.workspace_id) == ()
        assert registry.pin_reviewed_folder(renamed, chain).inserted
    finally:
        registry.db.close()
