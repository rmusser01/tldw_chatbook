"""Exercise named workspace exchange against the native registry."""

import sqlite3
from uuid import UUID, uuid4

import pytest

from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
from tldw_chatbook.Workspaces.models import DEFAULT_WORKSPACE_ID
from tldw_chatbook.Workspaces.registry_service import LocalWorkspaceRegistryService


def owner(registry, binding="personal-home", selection="installation"):
    from tldw_chatbook.Workspaces.workspace_sync import WorkspaceSync

    return WorkspaceSync(registry, binding, selection, lambda: None)


def record(name="Home workspace", *, description="Details", archived=False):
    return {"v": 1, "name": name, "description": description, "archived": archived}


@pytest.fixture
def registry(tmp_path):
    db = WorkspaceDB(tmp_path / "workspaces.sqlite")
    try:
        yield LocalWorkspaceRegistryService(db)
    finally:
        db.close()


def test_populated_library_consent_separate_ids_and_restart(registry):
    registry.ensure_default_workspace()
    registry.create_workspace(workspace_id="workspace-local-1", name="Desktop")
    registry.create_workspace(
        workspace_id="foreign", name="Remote", authority="remote-only"
    )
    sync = owner(registry)
    assert sync.can_bind() and not sync.selected()
    with pytest.raises(ValueError):
        sync.local_page("")
    sync.select()
    assert not owner(registry, binding="other").can_bind()
    assert not owner(registry, selection="another-device").selected()
    (uid,) = sync.local_page("")
    assert UUID(uid).version == 4
    staged = sync.outgoing(uid)
    assert staged["record"] == record("Desktop", description="")
    registry.rename_workspace("workspace-local-1", "Edited while sending")
    registry.db.close()
    assert owner(registry).outgoing(uid) == staged
    sync.acknowledge(staged, "one")
    assert sync.outgoing(uid)["record"]["name"] == "Edited while sending"


def test_receive_name_collision_and_passive_archive_preserve_local_authority(registry):
    registry.ensure_default_workspace()
    original = registry.create_workspace(
        workspace_id="workspace-local-1", name="Straße"
    )
    calls = []
    registry.set_agent_provisioner(
        lambda workspace: calls.append(workspace.workspace_id)
    )
    sync = owner(registry)
    sync.select()
    remote = str(uuid4())
    assert sync.apply(remote, "one", record("STRASSE")) == "held"
    (held,) = sync.reviews()
    assert held["reason"] == "name_collision" and not held["actionable"]
    assert sync.resolve(remote, "one", held["witness"], "home") == "held"
    registry.rename_workspace(original.workspace_id, "Different")
    assert sync.apply(remote, "one", record("STRASSE")) == "applied"
    arriving = next(w for w in registry.list_workspaces() if w.name == "STRASSE")
    assert arriving.workspace_id not in (original.workspace_id, remote)
    assert (
        arriving.assistant_defaults_explicit_none and not calls and not arriving.active
    )
    registry.link_membership(
        arriving.workspace_id, item_type="note", item_id="local-note", role="note"
    )
    registry.set_active_workspace(arriving.workspace_id)
    assert (
        sync.apply(
            remote, "two", record("Archived", archived=True), lineage=("one", True)
        )
        == "applied"
    )
    archived = registry.get_workspace(arriving.workspace_id)
    assert (
        archived.archive_revision == 1 and archived.archived_at and not archived.active
    )
    assert registry.get_active_workspace().workspace_id == DEFAULT_WORKSPACE_ID
    assert (
        sync.apply(remote, "three", record("Restored"), lineage=("two", True))
        == "applied"
    )
    restored = registry.get_workspace(arriving.workspace_id)
    assert (
        not restored.archived and not restored.active and restored.archive_revision == 2
    )
    assert [
        m.item_id for m in registry.list_workspace_memberships(restored.workspace_id)
    ] == ["local-note"]


def test_divergent_versions_stale_witness_and_missing_home(registry):
    sync = owner(registry)
    sync.select()
    remote = str(uuid4())
    assert sync.apply(remote, "one", record()) == "applied"
    workspace = registry.list_workspaces()[0]
    registry.rename_workspace(workspace.workspace_id, "Local edit")
    assert (
        sync.apply(remote, "two", record("Home edit"), lineage=("one", True)) == "held"
    )
    (held,) = sync.reviews()
    assert held["reason"] == "independent_edits" and held["actionable"]
    registry.rename_workspace(workspace.workspace_id, "More recent edit")
    assert not sync.reviews()[0]["actionable"]
    assert sync.resolve(remote, "two", held["witness"], "home") == "held"
    assert (
        sync.apply(remote, "two", record("Home edit"), lineage=("one", True)) == "held"
    )
    (held,) = sync.reviews()
    assert sync.resolve(remote, "two", held["witness"], "local") == "applied"
    staged = sync.outgoing(remote)
    assert (
        staged["expected_head"] == "two"
        and staged["record"]["name"] == "More recent edit"
    )
    sync.acknowledge(staged, "three")
    assert sync.apply(remote, "one", record(), lineage=("three", False)) == "held"
    assert sync.reviews()[0]["reason"] == "restored_home"
    assert sync.review_missing(set()) == {remote}
    (missing,) = sync.reviews()
    assert not missing["actionable"] and sync.outgoing(remote) is None
    assert sync.resolve(remote, None, missing["witness"], "local") == "held"


def test_receipt_failure_rolls_back_workspace_and_archive_observers(registry):
    sync = owner(registry)
    sync.select()
    uid = str(uuid4())
    assert sync.apply(uid, "one", record()) == "applied"
    workspace = registry.list_workspaces()[0]
    registry.set_active_workspace(workspace.workspace_id)
    events = []
    registry._active_workspace_changed = events.append
    with registry.db.connection() as conn:
        conn.execute(
            "CREATE TRIGGER fail_workspace_receipt BEFORE INSERT ON workspace_sync_receipts "
            "BEGIN SELECT RAISE(ABORT,'interrupted receipt'); END"
        )
    with pytest.raises(sqlite3.IntegrityError, match="interrupted receipt"):
        sync.apply(uid, "two", record(archived=True), lineage=("one", True))
    assert registry.get_active_workspace().workspace_id == workspace.workspace_id
    assert not registry.get_workspace(workspace.workspace_id).archived
    assert sync.acknowledged_head(uid) == "one" and events == []


def test_first_link_already_archived_preserves_unknown_chronology(registry):
    sync = owner(registry)
    sync.select()
    registry.create_workspace(workspace_id="open", name="Same name")
    uid = str(uuid4())
    assert sync.apply(uid, "first", record("Same name", archived=True)) == "applied"
    archived = next(
        w for w in registry.list_workspaces(include_archived=True) if w.archived
    )
    assert archived.archived_at is None and archived.archive_revision == 0
    assert (
        sync.apply(uid, "restored", record("Same name"), lineage=("first", True))
        == "held"
    )
    assert registry.get_workspace(archived.workspace_id).archived


def test_unrepresentable_edit_is_held_and_native_id_reuse_never_adopts(registry):
    sync = owner(registry)
    sync.select()
    uid = str(uuid4())
    assert sync.apply(uid, "first", record()) == "applied"
    old = registry.list_workspaces()[0]
    registry.rename_workspace(old.workspace_id, "a" * 65_536)
    assert (
        sync.apply(uid, "second", record("Changed"), lineage=("first", True)) == "held"
    )
    (held,) = sync.reviews()
    assert held["reason"] == "unsupported_local_record" and not held["actionable"]
    with registry.db.transaction(immediate=True) as conn:
        conn.execute(
            "DELETE FROM workspace_records WHERE workspace_id=?", (old.workspace_id,)
        )
    registry.create_workspace(
        workspace_id=old.workspace_id, name="Different native record"
    )
    assert (
        sync.apply(uid, "second", record("Changed"), lineage=("first", True)) == "held"
    )
    (held,) = sync.reviews()
    assert held["reason"] == "missing_local" and held["local"] is None
    (new_uid,) = sync.local_page("")
    assert new_uid != uid
    assert sync.resolve(uid, "second", held["witness"], "home") == "applied"
    assert registry.get_workspace(old.workspace_id).name == "Different native record"
    assert sync.outgoing(new_uid)["record"]["name"] == "Different native record"


@pytest.mark.parametrize("change", ["create", "rename"])
def test_native_edit_rechecks_unicode_name_reserved_by_arriving_workspace(
    registry, monkeypatch, change
):
    from contextlib import contextmanager

    from tldw_chatbook.Workspaces.registry_service import WorkspaceRegistryServiceError

    other_db = WorkspaceDB(registry.db.db_path)
    try:
        sync = owner(LocalWorkspaceRegistryService(other_db))
        sync.select()
        registry.create_workspace(workspace_id="existing", name="Before")
        begin = registry.db.transaction
        uid = str(uuid4())

        @contextmanager
        def race(*, immediate=None):
            assert sync.apply(
                uid,
                "one",
                record("STRASSE"),
                lineage=(sync.acknowledged_head(uid), True),
            ) in ("applied", "unchanged")
            with begin(immediate=immediate) as conn:
                yield conn

        monkeypatch.setattr(registry.db, "transaction", race)
        with pytest.raises(WorkspaceRegistryServiceError, match="already exists"):
            if change == "create":
                registry.create_workspace(workspace_id="late", name="Straße")
            else:
                registry.rename_workspace("existing", "Straße")
        assert [
            w.name for w in registry.list_workspaces() if w.name.casefold() == "strasse"
        ] == ["STRASSE"]
    finally:
        other_db.close()


def test_archive_awaits_native_rename_when_default_fallback_name_is_taken(registry):
    sync = owner(registry)
    sync.select()
    uid = str(uuid4())
    assert sync.apply(uid, "first", record()) == "applied"
    current = registry.list_workspaces()[0]
    registry.set_active_workspace(current.workspace_id)
    registry.create_workspace(workspace_id="duplicate", name="Default")
    assert (
        sync.apply(uid, "two", record(archived=True), lineage=("first", True)) == "held"
    )
    assert registry.get_active_workspace().workspace_id == current.workspace_id
    (held,) = sync.reviews()
    assert held["reason"] == "name_collision" and not held["actionable"]
    registry.rename_workspace("duplicate", "Old project")
    assert (
        sync.apply(uid, "two", record(archived=True), lineage=("first", True))
        == "applied"
    )
    assert registry.get_active_workspace().workspace_id == DEFAULT_WORKSPACE_ID


def test_restored_identity_pending_adoption_cannot_recreate_missing_home(registry):
    sync = owner(registry)
    sync.select()
    registry.create_workspace(workspace_id="restored", name="Local before first link")
    (uid,) = sync.local_page("")
    assert sync.apply(uid, "old-home", record("Separately edited home")) == "held"
    assert sync.reviews()[0]["reason"] == "identity_collision"
    assert sync.review_missing(set()) == {uid}
    (missing,) = sync.reviews()
    assert missing["reason"] == "missing_from_home" and not missing["actionable"]
    assert sync.outgoing(uid) is None


@pytest.mark.asyncio
async def test_research_description_changes_follow_existing_workspace_and_preserve_independent_edits(
    registry,
):
    from tldw_chatbook.Research_Workspace.local_adapter import (
        LocalResearchWorkspaceAdapter,
    )
    from tldw_chatbook.Workspaces.registry_service import WorkspaceRegistryServiceError

    research = LocalResearchWorkspaceAdapter(registry)
    ws = await research.create_workspace(name="Original", description="Before")
    sync = owner(registry)
    sync.select()
    (uid,) = sync.local_page("")
    sync.acknowledge(sync.outgoing(uid), "first")
    captured = registry.get_workspace(ws.ref.workspace_id)
    await research.update_workspace(ws.ref, name="Renamed")
    saved = registry.update_workspace_metadata(
        ws.ref.workspace_id, description="A multiline\nfield", expected=captured
    )
    assert saved.name == "Renamed"
    assert (await research.get_workspace(ws.ref)).description == "A multiline\nfield"
    with pytest.raises(WorkspaceRegistryServiceError, match="changed"):
        registry.update_workspace_metadata(
            ws.ref.workspace_id, description="Stale", expected=captured
        )
    assert sync.outgoing(uid)["record"] == record(
        "Renamed", description="A multiline\nfield"
    )
    cleared = await research.update_workspace(ws.ref, description="")
    assert (
        cleared.ref == ws.ref
        and cleared.description == ""
        and cleared.name == "Renamed"
    )
