"""Research replication uses the native workspace, source and Media owners."""

from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
import sqlite3
from uuid import uuid4

import pytest

from tldw_chatbook.Chat.rag_scope import RagScope, ScopeItem
from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase
from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
from tldw_chatbook.Sync_Interop import media_originals
from tldw_chatbook.Sync_Interop.reading_contract import ReadingBookmarkHold
from tldw_chatbook.Workspaces.registry_service import LocalWorkspaceRegistryService
from tldw_chatbook.Workspaces.research_source_sync import ResearchSourceSync


def uid():
    return str(uuid4())


@contextmanager
def device(path, *, media_scope="media-home", workspace_key="workspace-installation"):
    wsdb = WorkspaceDB(path / "workspace.sqlite")
    media = MediaDatabase(path / "media.sqlite", client_id="local")
    registry = LocalWorkspaceRegistryService(wsdb)
    try:
        yield ResearchSourceSync(
            registry,
            "owner",
            "source-installation",
            lambda: None,
            workspace_key=workspace_key,
            media_db=media,
            media_scope=media_scope,
        )
    finally:
        wsdb.close()
        media.close()


def enroll(sync, workspace):
    sync.workspace.select()
    assert (
        sync.workspace.apply(
            workspace,
            "workspace-head",
            dict(v=1, name="Research", description="", archived=False),
        )
        == "applied"
    )
    sync.select()
    media_originals._bind(sync.media_db, "media-home", lambda: None)
    return sync.registry.list_workspaces()[0].workspace_id


def admit_media(db, media_uid):
    data = media_uid.encode()
    event = dict(
        head="original",
        record=dict(
            media_uuid=media_uid,
            state="active",
            media_type="document",
            title="Source",
            author=None,
            original=dict(
                filename="source.txt",
                content_type="text/plain",
                size_bytes=len(data),
                payload_hash="sha256:" + sha256(data).hexdigest(),
            ),
        ),
    )
    assert (
        media_originals._install(db, "media-home", event, BytesIO(data), lambda: None)
        == "applied"
    )
    return str(db.get_media_by_uuid(media_uid)["id"])


def test_distinct_installations_replay_edit_reorder_remove_and_reopen(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    workspace, a, b = uid(), uid(), uid()
    with device(first) as sender:
        sender_native = enroll(sender, workspace)
        a1, b1 = [admit_media(sender.media_db, m) for m in (a, b)]
        assert sender.outgoing(workspace) is None
        links = [
            sender.registry.link_membership(sender_native, item_type="media", item_id=i)
            for i in (a1, b1)
        ]
        sender.registry.reorder_workspace_sources(
            sender_native, tuple(i.membership_id for i in reversed(links))
        )
        staged = sender.outgoing(workspace)
        assert [s["media_id"] for s in staged["record"]["sources"]] == [b, a]
        assert staged["record"]["selection"] is None
        sender.registry.set_workspace_scope(
            sender_native, RagScope((ScopeItem("media", a1),), "now", True)
        )
    with device(first) as sender:
        assert sender.outgoing(workspace) == staged
        sender.acknowledge(staged, "first")
        sender.acknowledge(staged, "first")
        subset = sender.outgoing(workspace)
        assert subset["record"]["selection"] == [staged["record"]["sources"][1]["id"]]
        sender.acknowledge(subset, "second")
    with device(second) as receiver:
        receiver_native = enroll(receiver, workspace)
        assert receiver_native != sender_native
        admit_media(receiver.media_db, uid())
        b2, a2 = [admit_media(receiver.media_db, m) for m in (b, a)]
        assert (a1, b1) != (a2, b2)
        assert receiver.apply(workspace, "first", staged["record"]) == "applied"
        assert receiver.registry.get_workspace_scope(receiver_native) is None
        assert (
            receiver.apply(
                workspace, "second", subset["record"], lineage=("first", True)
            )
            == "applied"
        )
    with device(second) as receiver:
        rows, _ = receiver.registry.list_workspace_source_memberships(receiver_native)
        assert [r.item_id for r in rows] == [b2, a2]
        assert {r.membership_id for r in rows}.isdisjoint(
            r.membership_id for r in links
        )
        assert receiver.registry.get_workspace_scope(receiver_native).items == (
            ScopeItem("media", a2),
        )
        receiver.registry.unlink_membership(
            receiver_native, item_type="media", item_id=a2
        )
        change = receiver.outgoing(workspace)
        assert change["record"] == {
            "v": 1,
            "sources": staged["record"]["sources"][:1],
            "selection": [],
        }
        receiver.acknowledge(change, "third")
        assert receiver.media_db.get_media_by_uuid(a)["id"] == int(a2)
    with device(first) as sender:
        assert (
            sender.apply(workspace, "third", change["record"], lineage=("second", True))
            == "applied"
        )
    with device(first) as sender:
        assert sender.registry.list_workspace_media_source_ids(sender_native) == (b1,)
        scope = sender.registry.get_workspace_scope(sender_native)
        assert scope.empty_is_scoped and scope.items == ()
        assert sender.media_db.get_media_by_uuid(a)["id"] == int(a1)
        assert sender.outgoing(workspace) is None


def test_dependency_holds_retry_without_partial_replacement(tmp_path):
    workspace, a, b = uid(), uid(), uid()
    submitted = {
        "v": 1,
        "sources": [{"id": uid(), "media_id": m} for m in (a, b)],
        "selection": [],
    }
    empty = {"v": 1, "sources": [], "selection": None}
    with device(tmp_path) as sync:
        with pytest.raises(ValueError):
            sync.select()
        native = enroll(sync, workspace)
        admit_media(sync.media_db, a)
        assert sync.apply(workspace, "one", submitted) == "held"
        assert sync.registry.list_workspace_media_source_ids(native) == ()
        assert sync.reviews()[0]["reason"] == "media_unavailable"
    with device(tmp_path) as sync:
        b_id = admit_media(sync.media_db, b)
        with pytest.raises(ValueError, match="different sources"):
            sync.apply(workspace, "one", empty)
        assert sync.apply(workspace, "one", submitted) == "applied"
        assert sync.media_db.mark_as_trash(int(b_id))
        assert sync.apply(workspace, "two", empty, lineage=("one", True)) == "held"
        assert len(sync.registry.list_workspace_media_source_ids(native)) == 2
        assert sync.media_db.restore_from_trash(int(b_id))
    with device(tmp_path, media_scope=None) as sync:
        assert sync.apply(workspace, "two", empty, lineage=("one", True)) == "held"
    with device(tmp_path, media_scope="different") as sync:
        assert sync.apply(workspace, "two", empty, lineage=("one", True)) == "held"
    with device(tmp_path, workspace_key="different") as sync:
        assert not sync.selected()
        with pytest.raises(ValueError):
            sync.apply(workspace, "two", empty, lineage=("one", True))
    with device(tmp_path) as sync:
        assert sync.apply(workspace, "two", empty, lineage=("one", True)) == "applied"
        assert sync.registry.list_workspace_media_source_ids(native) == ()
        assert sync.registry.get_workspace_scope(native) is None


def test_stale_review_identity_conflict_missing_head_and_receipt_failure(tmp_path):
    workspace, a, b = uid(), uid(), uid()
    with device(tmp_path) as sync:
        native = enroll(sync, workspace)
        a_id = admit_media(sync.media_db, a)
        b_id = admit_media(sync.media_db, b)
        a_assoc = uid()
        base = {"v": 1, "sources": [{"id": a_assoc, "media_id": a}], "selection": None}
        assert sync.apply(workspace, "one", base) == "applied"
        remote = {**base, "selection": [a_assoc]}
        sync.registry.link_membership(native, item_type="media", item_id=b_id)
        assert sync.apply(workspace, "two", remote, lineage=("one", True)) == "held"
        (review,) = sync.reviews()
        assert review["actionable"] and review["reason"] == "independent_edits"
        sync.registry.set_workspace_scope(native, RagScope((), "edit", True))
        assert sync.resolve(workspace, "two", review["witness"], "home") == "held"
        assert not sync.reviews()[0]["actionable"]
        assert sync.apply(workspace, "two", remote, lineage=("one", True)) == "held"
        assert (
            sync.resolve(workspace, "two", sync.reviews()[0]["witness"], "home")
            == "applied"
        )
        assert sync.registry.list_workspace_media_source_ids(native) == (a_id,)
        wrong = {**base, "sources": [{"id": a_assoc, "media_id": b}]}
        assert sync.apply(workspace, "three", wrong, lineage=("two", True)) == "held"
        assert sync.reviews()[0]["reason"] == "association_changed"
        assert sync.registry.list_workspace_media_source_ids(native) == (a_id,)
        assert sync.apply(workspace, "two", remote) == "unchanged"
        with sync.db.transaction() as conn:
            conn.execute("""CREATE TRIGGER refuse_source BEFORE INSERT ON research_sync_receipts
                         BEGIN SELECT RAISE(ABORT,'interrupted'); END""")
        with pytest.raises(sqlite3.IntegrityError, match="interrupted"):
            sync.apply(
                workspace,
                "four",
                {"v": 1, "sources": [], "selection": None},
                lineage=("two", True),
            )
        assert sync.registry.list_workspace_media_source_ids(native) == (a_id,)
        assert sync.acknowledged_head(workspace) == "two"
        assert sync.review_missing(set()) == {workspace}
        assert sync.outgoing(workspace) is None


def test_unacknowledged_local_media_and_unrelated_local_scope_stay_private(tmp_path):
    workspace, a = uid(), uid()
    with device(tmp_path) as sync:
        native = enroll(sync, workspace)
        a_id = admit_media(sync.media_db, a)
        sync.registry.link_membership(native, item_type="media", item_id=a_id)
        sync.registry.set_workspace_scope(
            native, RagScope((ScopeItem("note", "private"),), "old")
        )
        with pytest.raises(ReadingBookmarkHold, match="unsupported_local_scope"):
            sync.outgoing(workspace)
        assert (
            sync.apply(workspace, "one", {"v": 1, "sources": [], "selection": None})
            == "held"
        )
        assert sync.registry.get_workspace_scope(native).items == (
            ScopeItem("note", "private"),
        )
        sync.registry.set_workspace_scope(native, None)
        sync.review_missing(set())
        with sync.media_db.transaction() as conn:
            conn.execute("DELETE FROM media_original_receipts WHERE media_uuid=?", (a,))
        with pytest.raises(ReadingBookmarkHold, match="media_unavailable"):
            sync.outgoing(workspace)


def test_retry_revalidates_current_source_policy_without_losing_staged_change(tmp_path):
    workspace, a = uid(), uid()
    with device(tmp_path) as sync:
        native = enroll(sync, workspace)
        local = admit_media(sync.media_db, a)
        member = sync.registry.link_membership(native, item_type="media", item_id=local)
        staged = sync.outgoing(workspace)

        def policy(value):
            with sync.db.transaction(immediate=True) as conn:
                conn.execute(
                    "UPDATE workspace_memberships SET transfer_policy=? WHERE membership_id=?",
                    (value, member.membership_id),
                )

        policy("local-only")
        with pytest.raises(ReadingBookmarkHold, match="unsupported_local_record"):
            sync.outgoing(workspace)
        policy("reference")
        assert sync.outgoing(workspace) == staged
