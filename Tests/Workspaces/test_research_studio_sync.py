"""Native Studio sync under separate consent, replay and divergent histories."""

from contextlib import closing, contextmanager
import sqlite3
from uuid import uuid4

import pytest

from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
from tldw_chatbook.Sync_Interop.reading_contract import ReadingBookmarkHold
from tldw_chatbook.Workspaces.registry_service import LocalWorkspaceRegistryService
from tldw_chatbook.Workspaces.research_studio import ResearchStudioStore


def ident():
    return str(uuid4())


def snapshot(workspace, **fields):
    artifact = dict(
        artifact_type="summary",
        title="Field notes",
        content="The first report.",
        content_type="text/markdown",
        preview_text=None,
        summary=None,
        source_ids=[],
        data={},
        metadata={},
    )
    artifact.update(fields)
    return dict(v=1, workspace_id=workspace, deleted=False, artifact=artifact)


def removed(workspace):
    return dict(v=1, workspace_id=workspace, deleted=True, artifact=None)


def parent(sync, workspace):
    sync.workspace.select()
    sync.workspace.apply(
        workspace, "parent", dict(v=1, name="Field", description="", archived=False)
    )
    return sync.registry.list_workspaces()[0].workspace_id


@contextmanager
def device(tmp_path, workspace=None, *, key="studio-device", binding="home"):
    from tldw_chatbook.Workspaces.research_studio_sync import ResearchStudioSync

    with closing(WorkspaceDB(tmp_path / "workspaces.sqlite")) as db:
        registry = LocalWorkspaceRegistryService(db)
        sync = ResearchStudioSync(
            registry, binding, key, lambda: None, workspace_key="workspace-device"
        )
        if workspace:
            parent(sync, workspace)
            sync.select()
        yield sync, ResearchStudioStore(registry)


def test_conditional_retry_is_immutable_after_local_edits_and_reopen(tmp_path):
    workspace = ident()
    with device(tmp_path) as (sync, store):
        assert not sync.can_bind()
        with pytest.raises(ValueError):
            sync.select()
        native = parent(sync, workspace)
        saved = store.create(native, **snapshot(workspace)["artifact"])
        assert sync.can_bind() and not sync.selected()
        with pytest.raises(ValueError):
            sync.local_page("")
        sync.select()
        (uid,) = sync.local_page("")
        assert uid != saved.id
        first = sync.outgoing(uid)
        assert first["record"] == snapshot(workspace)
        assert first["expected_head"] is None
        store.update(native, saved.id, expected_version=1, title="Changed")
    with device(tmp_path, key="other-device") as (other, _):
        assert not other.selected()
        with pytest.raises(ValueError):
            other.outgoing(uid)
    with device(tmp_path, binding="unrelated") as (other, _):
        assert not other.selected() and not other.can_bind()
    with device(tmp_path) as (sync, store):
        assert sync.selected()
        assert sync.outgoing(uid) == first
        with pytest.raises(ReadingBookmarkHold):
            sync.acknowledge(dict(first, mutation_id=ident()), "first")
        sync.acknowledge(first, "first")
        sync.acknowledge(first, "first")
        second = sync.outgoing(uid)
        assert second["record"] == dict(
            snapshot(workspace, title="Changed"), history=[first["record"]["artifact"]]
        )
        assert second["expected_head"] == "first"
        sync.acknowledge(second, "second")
        assert sync.outgoing(uid) is None
        store.delete(native, saved.id, expected_version=2)
        deletion = sync.outgoing(uid)
        assert deletion["record"] == removed(workspace)
        sync.acknowledge(deletion, "gone")
        assert sync.outgoing(uid) is None
        assert (
            sync.apply(uid, "restored", snapshot(workspace), lineage=("gone", True))
            == "held"
        )
        assert store.list(native) == ((), 0)


def test_mixed_populated_stores_install_distinct_native_ids_and_receipts_together(
    tmp_path,
):
    workspace, uid, unknown = ident(), ident(), ident()
    record = snapshot(workspace)
    with device(tmp_path, workspace) as (sync, store):
        native = sync.registry.list_workspaces()[0].workspace_id
        own = store.create(native, **record["artifact"])
        assert sync.apply(unknown, "wrong", snapshot(ident())) == "held"
        assert not sync.reviews()[0]["actionable"]
        assert store.list(native) == ((own,), 1)
        with sync.db.transaction() as conn:
            conn.execute("""CREATE TRIGGER refuse BEFORE INSERT ON studio_sync_receipts
                         BEGIN SELECT RAISE(ABORT,'test receipt failure'); END""")
        with pytest.raises(sqlite3.IntegrityError, match="test receipt failure"):
            sync.apply(uid, "one", record)
        assert sync.acknowledged_head(uid) is None
        assert store.list(native) == ((own,), 1)
        with sync.db.transaction() as conn:
            conn.execute("DROP TRIGGER refuse")
        assert sync.apply(uid, "one", record) == "applied"
        assert sync.apply(uid, "one", record) == "unchanged"
        items, count = store.list(native)
        assert count == 2 and own in items
        remote = next(item for item in items if item.id != own.id)
        assert remote.id != uid and remote.content == "The first report."
        assert sync.outgoing(uid) is None
        with pytest.raises(ValueError):
            sync.apply(uid, "one", snapshot(workspace, title="Changed revision"))
        assert (
            sync.apply(uid, "wrong-parent", snapshot(ident()), lineage=("one", True))
            == "held"
        )
        assert (
            sync.apply(
                uid,
                "wrong-kind",
                snapshot(workspace, artifact_type="report"),
                lineage=("one", True),
            )
            == "held"
        )
        assert store.get(native, remote.id) == remote
        assert (
            sync.apply(
                uid,
                "two",
                snapshot(workspace, content="From browser"),
                lineage=("one", True),
            )
            == "applied"
        )
        assert store.get(native, remote.id).content == "From browser"
        assert store.get(native, remote.id).version == 2
        assert (
            sync.apply(uid, "three", removed(workspace), lineage=("two", True))
            == "applied"
        )
        assert store.list(native) == ((own,), 1)
        assert sync.outgoing(uid) is None


def test_review_witness_covers_even_reverted_edits_and_changed_home_history(tmp_path):
    workspace, uid = ident(), ident()
    with device(tmp_path, workspace) as (sync, store):
        native = sync.registry.list_workspaces()[0].workspace_id
        assert sync.apply(uid, "one", snapshot(workspace)) == "applied"
        (saved,) = store.list(native)[0]
        store.update(native, saved.id, expected_version=1, title="Local")
        request = sync.outgoing(uid)
        sync.rejected(request)
        other = snapshot(workspace, title="Home")
        assert sync.apply(uid, "two", other, lineage=("one", True)) == "held"
        (review,) = sync.reviews()
        assert review["actionable"] and review["reason"] == "independent_edits"
        assert review["local"]["artifact"]["title"] == "Local"
        assert review["record"] == other
        assert sync.outgoing(uid) is None
        store.update(native, saved.id, expected_version=2, title="Temp")
        store.update(native, saved.id, expected_version=3, title="Local")
        assert sync.resolve(uid, "two", review["witness"], "home") == "held"
        assert sync.apply(uid, "two", other, lineage=("one", True)) == "held"
        assert (
            sync.resolve(uid, "two", sync.reviews()[0]["witness"], "local") == "applied"
        )
        new = sync.outgoing(uid)
        assert (
            new["expected_head"] == "two"
            and new["record"]["artifact"]["title"] == "Local"
        )
        sync.acknowledge(new, "three")
        assert sync.apply(uid, "old", other, lineage=("three", False)) == "held"
        (restored,) = sync.reviews()
        assert restored["reason"] == "restored_home"
        assert sync.resolve(uid, "old", restored["witness"], "home") == "applied"
        assert store.get(native, saved.id).title == "Home"
        assert sync.review_missing(set()) == {uid}
        assert sync.reviews()[0]["reason"] == "missing_from_home"
        assert sync.outgoing(uid) is None
        assert sync.apply(uid, "old", other) == "unchanged"
        assert sync.reviews() == []


def test_keep_local_against_home_removal_creates_an_independent_output(tmp_path):
    workspace, uid = ident(), ident()
    with device(tmp_path, workspace) as (sync, store):
        native = sync.registry.list_workspaces()[0].workspace_id
        assert sync.apply(uid, "one", snapshot(workspace)) == "applied"
        (saved,) = store.list(native)[0]
        store.update(native, saved.id, expected_version=1, content="New local text")
        assert (
            sync.apply(uid, "gone", removed(workspace), lineage=("one", True)) == "held"
        )
        (review,) = sync.reviews()
        assert review["actionable"]
        assert sync.resolve(uid, "gone", review["witness"], "local") == "applied"
        assert sync.outgoing(uid) is None
        (copy,) = store.list(native)[0]
        assert copy.id != saved.id and copy.content == "New local text"
        assert store.get(native, saved.id) is None
        (fresh,) = set(sync.local_page("")) - {uid}
        outgoing = sync.outgoing(fresh)
        assert outgoing["expected_head"] is None
        assert outgoing["record"] == dict(
            snapshot(workspace, content="New local text"),
            history=[snapshot(workspace)["artifact"]],
        )


def test_studio_holds_unacknowledged_parent_and_rejects_an_in_place_type_change(
    tmp_path,
):
    with device(tmp_path) as (sync, store):
        sync.workspace.select()
        sync.select()
        sync.registry.create_workspace(workspace_id="new", name="Unsynced")
        item = store.create(
            "new", artifact_type="summary", title="One", content="Draft"
        )
        (uid,) = sync.local_page("")
        with pytest.raises(ReadingBookmarkHold):
            sync.outgoing(uid)
        (workspace,) = sync.workspace.local_page("")
        sync.workspace.acknowledge(sync.workspace.outgoing(workspace), "parent")
        sync.acknowledge(sync.outgoing(uid), "one")
        store.delete("new", item.id, expected_version=1)
        changed = snapshot(workspace, artifact_type="quiz")
        assert sync.apply(uid, "two", changed, lineage=("one", True)) == "held"
        assert not sync.reviews()[0]["actionable"]


def test_unsettled_source_holds_one_item_and_later_resolves_through_native_owner(
    tmp_path,
):
    from Tests.Workspaces.test_research_source_sync import (
        admit_media,
        device as source_device,
        enroll,
    )
    from tldw_chatbook.Workspaces.research_studio_sync import ResearchStudioSync

    workspace, uid, association, media = ident(), ident(), ident(), ident()
    with source_device(tmp_path) as sources:
        native = enroll(sources, workspace)
        sync = ResearchStudioSync(
            sources.registry,
            "owner",
            "studio",
            lambda: None,
            workspace_key="workspace-installation",
        )
        sync.select()
        store = ResearchStudioStore(sources.registry)
        question = dict(
            question="One?", options=["1", "2"], answer="1", sourceMediaId=media
        )
        item = snapshot(
            workspace,
            artifact_type="quiz",
            data={"questions": [question]},
            source_ids=[dict(id=association, media_id=media)],
        )
        assert sync.apply(uid, "one", item) == "held"
        assert store.list(native) == ((), 0)
        assert sync.acknowledged_head(uid) is None
        assert sync.apply(ident(), "unrelated", snapshot(workspace)) == "applied"
        target = admit_media(sources.media_db, media)
        assert (
            sources.apply(
                workspace,
                "linked",
                dict(v=1, sources=item["artifact"]["source_ids"], selection=None),
            )
            == "applied"
        )
        assert sync.apply(uid, "one", item) == "applied"
        saved = next(
            row for row in store.list(native)[0] if row.artifact_type == "quiz"
        )
        assert saved.data["questions"][0]["sourceMediaId"] == int(target)
        assert saved.source_ids == (
            sources.registry.list_workspace_source_memberships(native)[0][
                0
            ].membership_id,
        )
        assert sync.outgoing(uid) is None
        store.update(native, saved.id, expected_version=1, title="Edited")
        outgoing = sync.outgoing(uid)
        assert outgoing["record"]["artifact"]["data"] == {"questions": [question]}
        # A lost reply can coincide with an unresolved source edit. A scan must
        # not bury that immutable request under an unresolvable review.
        from tldw_chatbook.Chat.rag_scope import RagScope

        sources.registry.set_workspace_scope(native, RagScope((), "now", True))
        changed = sources.outgoing(workspace)
        with pytest.raises(ReadingBookmarkHold):
            sync.outgoing(uid)
        assert (
            sync.apply(uid, "two", outgoing["record"], lineage=("one", True)) == "held"
        )
        sources.acknowledge(changed, "edited-selection")
        assert sync.outgoing(uid) == outgoing
        sync.acknowledge(outgoing, "two")
        assert sync.outgoing(uid) is None and sync.reviews() == []
        sources.registry.unlink_membership(native, item_type="media", item_id=target)
        with pytest.raises(ReadingBookmarkHold):
            sync.outgoing(uid)
