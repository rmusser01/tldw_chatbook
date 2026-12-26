"""Quick Note relationships bridge two durable native owners."""

from contextlib import contextmanager
import sqlite3
from uuid import uuid4

import pytest

from Tests.Sync_Interop.test_notes_replica_repository import envelope, replica
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
from tldw_chatbook.Workspaces.registry_service import LocalWorkspaceRegistryService
from tldw_chatbook.Workspaces.research_quick_note_sync import ResearchQuickNoteSync


@contextmanager
def device(path, workspace, *, enroll=False):
    wsdb = WorkspaceDB(path / "workspaces.sqlite")
    notes = CharactersRAGDB(path / "notes.sqlite", "local")
    registry = LocalWorkspaceRegistryService(wsdb)
    sync = ResearchQuickNoteSync(
        registry,
        "home",
        "notes-install",
        lambda: None,
        workspace_key="workspaces",
        notes_db=notes,
        notes_scope=("home", "alice", "ds"),
    )
    try:
        if enroll:
            sync.workspace.select()
            sync.workspace.apply(
                workspace,
                "workspace-head",
                dict(v=1, name="Research", description="", archived=False),
            )
            sync.select()
            assert replica(notes).apply_note_envelope(envelope())["status"] == "applied"
        yield sync, registry.list_workspaces()[0].workspace_id
    finally:
        wsdb.close()
        notes.close_connection()


def graph(*tags):
    return {
        "v": 1,
        "notes": [
            {"note_id": "note-1", "tags": list(tags), "messages": [], "sources": []}
        ],
    }


def test_replay_after_notes_commit_preserves_other_membership_and_note(tmp_path):
    workspace = str(uuid4())
    with device(tmp_path, workspace, enroll=True) as (sync, native):
        with sync.db.transaction() as conn:
            conn.execute("""CREATE TRIGGER fail_receipt BEFORE INSERT ON quick_note_sync_receipts
                       BEGIN SELECT RAISE(ABORT,'interrupted'); END""")
        with pytest.raises(sqlite3.IntegrityError, match="interrupted"):
            sync.apply(workspace, "home-1", graph("remote"))
        assert sync.registry.list_workspace_note_memberships(native)[1] == 0
        with sync.db.transaction() as conn:
            conn.execute("DROP TRIGGER fail_receipt")
    with device(tmp_path, workspace) as (sync, native):
        assert sync.apply(workspace, "home-1", graph("remote")) in (
            "applied",
            "unchanged",
        )
        assert sync.registry.list_workspace_note_memberships(native)[1] == 1
        assert sync.notes_db.research_note_rows(["note-1"])["note-1"]["keywords"] == [
            "remote"
        ]
        other = sync.registry.create_workspace(workspace_id="other", name="Other")
        sync.registry.link_membership(
            other.workspace_id, item_type="note", role="note", item_id="note-1"
        )
        empty = {"v": 1, "notes": []}
        assert (
            sync.apply(workspace, "home-2", empty, lineage=("home-1", True))
            == "applied"
        )
        assert sync.registry.list_workspace_note_memberships(native)[1] == 0
        assert sync.registry.list_workspace_note_memberships(other.workspace_id)[1] == 1
        assert sync.notes_db.get_note_by_id("note-1")["content"] == "needle\n> 猫"
        assert sync.outgoing(workspace) is None


def test_unavailable_note_or_provenance_keeps_complete_graph(tmp_path):
    workspace = str(uuid4())
    with device(tmp_path, workspace, enroll=True) as (sync, native):
        assert sync.apply(workspace, "h1", graph("first")) == "applied"
        invalid = graph("second")
        invalid["notes"][0]["sources"] = [str(uuid4())]
        assert sync.apply(workspace, "h2", invalid, lineage=("h1", True)) == "held"
        assert sync.notes_db.research_note_rows(["note-1"])["note-1"]["keywords"] == [
            "first"
        ]
        assert sync.acknowledged_head(workspace) == "h1"
        assert not sync.reviews()[0]["actionable"]


def test_existing_library_tags_are_preserved_when_link_added(tmp_path):
    workspace = str(uuid4())
    with device(tmp_path, workspace, enroll=True) as (sync, native):
        key = sync.notes_db.add_keyword("local-tag")
        sync.notes_db.link_note_to_keyword("note-1", key)
        assert sync.apply(workspace, "home-1", graph("remote-tag")) == "held"
        assert sync.notes_db.research_note_rows(["note-1"])["note-1"]["keywords"] == [
            "local-tag"
        ]
        assert not sync.registry.list_workspace_note_memberships(native)[0]


def test_conflict_review_rechecks_native_metadata_and_account(tmp_path):
    workspace = str(uuid4())
    with device(tmp_path, workspace, enroll=True) as (sync, native):
        sync.registry.link_membership(
            native, item_type="note", item_id="note-1", role="note"
        )
        submitted = sync.outgoing(workspace)
        assert submitted["record"] == graph()
        assert sync.outgoing(workspace) == submitted
        sync.acknowledge(submitted, "first")
        sync.acknowledge(submitted, "first")
        keyword = sync.notes_db.add_keyword("local")
        sync.notes_db.link_note_to_keyword("note-1", keyword)
        assert (
            sync.apply(workspace, "second", graph("home"), lineage=("first", True))
            == "held"
        )
        (review,) = sync.reviews()
        assert review["actionable"] and review["note_titles"]["note-1"]
        another = sync.notes_db.add_keyword("later")
        sync.notes_db.link_note_to_keyword("note-1", another)
        assert sync.resolve(workspace, "second", review["witness"], "home") == "held"
        assert not sync.reviews()[0]["actionable"]
        assert (
            sync.apply(workspace, "second", graph("home"), lineage=("first", True))
            == "held"
        )
        assert (
            sync.resolve(workspace, "second", sync.reviews()[0]["witness"], "home")
            == "applied"
        )
        assert sync.notes_db.research_note_rows(["note-1"])["note-1"]["keywords"] == [
            "home"
        ]
        # The canonical row's optimistic version fences an editor holding its pre-sync draft.
        from tldw_chatbook.DB.ChaChaNotes_DB import ConflictError

        with pytest.raises(ConflictError):
            sync.notes_db.update_note("note-1", {"content": "stale"}, 1)
        sync.notes_scope = ("home", "someone-else", "ds")
        assert (
            sync.apply(
                workspace, "third", {"v": 1, "notes": []}, lineage=("second", True)
            )
            == "held"
        )
        assert sync.registry.list_workspace_note_memberships(native)[1] == 1


def test_prepared_replay_preserves_concurrent_local_edit(tmp_path):
    workspace = str(uuid4())
    with device(tmp_path, workspace, enroll=True) as (sync, native):
        assert sync.apply(workspace, "one", graph("base")) == "applied"
        with sync.db.transaction() as conn:
            conn.execute("""CREATE TRIGGER fail_receipt BEFORE INSERT ON quick_note_sync_receipts
                       BEGIN SELECT RAISE(ABORT,'interrupted'); END""")
        with pytest.raises(sqlite3.IntegrityError, match="interrupted"):
            sync.apply(workspace, "two", graph("home"), lineage=("one", True))
        with sync.db.transaction() as conn:
            conn.execute("DROP TRIGGER fail_receipt")
        # The editor saw the partially installed home keywords before the workspace recovered.
        key = sync.notes_db.add_keyword("local")
        sync.notes_db.link_note_to_keyword("note-1", key)
    with device(tmp_path, workspace) as (sync, native):
        assert (
            sync.apply(workspace, "two", graph("home"), lineage=("one", True)) == "held"
        )
        assert sync.notes_db.research_note_rows(["note-1"])["note-1"]["keywords"] == [
            "home",
            "local",
        ]
        assert sync.acknowledged_head(workspace) == "one"
        assert sync.reviews()[0]["reason"] == "independent_edits"


def test_eligible_source_provenance_translates_ids_and_refuses_trashed_media(tmp_path):
    from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase
    from tldw_chatbook.Research_Workspace.quick_notes import split_note_keywords
    from tldw_chatbook.Sync_Interop import media_originals
    from tldw_chatbook.Workspaces.research_source_sync import ResearchSourceSync
    from Tests.Workspaces.test_research_source_sync import admit_media

    workspace = str(uuid4())
    media = MediaDatabase(tmp_path / "media.sqlite", client_id="local")
    try:
        with device(tmp_path, workspace, enroll=True) as (sync, native):
            source = ResearchSourceSync(
                sync.registry,
                "home",
                "sources",
                lambda: None,
                workspace_key="workspaces",
                media_db=media,
                media_scope="media-home",
            )
            source.select()
            sync.source_owner = source
            media_originals._bind(media, "media-home", lambda: None)
            media_id = admit_media(media, str(uuid4()))
            member = sync.registry.link_membership(
                native, item_type="media", item_id=media_id
            )
            staged = source.outgoing(workspace)
            source.acknowledge(staged, "source-head")
            source_uid = staged["record"]["sources"][0]["id"]
            assert source_uid != member.membership_id
            entry = graph("tag")
            entry["notes"][0]["sources"] = [source_uid]
            assert sync.apply(workspace, "first", entry) == "applied"
            keys = sync.notes_db.research_note_rows(["note-1"])["note-1"]["keywords"]
            assert split_note_keywords(keys) == (("tag",), (), (member.membership_id,))
            sync.notes_db.link_note_to_keyword(
                "note-1", sync.notes_db.add_keyword("new")
            )
            sent = sync.outgoing(workspace)
            assert sent["record"]["notes"][0]["sources"] == [source_uid]
            assert media.mark_as_trash(int(media_id))
            from tldw_chatbook.Sync_Interop.reading_contract import ReadingBookmarkHold

            with pytest.raises(ReadingBookmarkHold):
                sync.outgoing(workspace)
    finally:
        media.close()


def test_purge_barrier_and_missing_message_block_a_staged_link(tmp_path):
    workspace = str(uuid4())
    with device(tmp_path, workspace, enroll=True) as (sync, native):
        missing = graph("home")
        missing["notes"][0]["messages"] = ["unproven"]
        assert sync.apply(workspace, "missing-message", missing) == "held"
        assert sync.reviews()[0]["reason"] == "message_unavailable"
        with sync.notes_db.transaction(immediate=True) as cursor:
            cursor.execute("""INSERT INTO note_sync_purge_scopes
                (scope_id,server_profile_id,authenticated_principal_id,dataset_id,authority_id,owner_id,
                dataset_generation,verified_dev,verified_ino,verified_generation,verified_device_id)
                VALUES(1,'home','alice','ds','authority','alice','gen',1,2,'gen','device')""")
            cursor.execute("INSERT INTO note_sync_purges VALUES(1,'purge',1)")
            cursor.execute(
                "INSERT INTO note_sync_purge_items VALUES(1,'purge','note-1','event-1','note-1')"
            )
        assert sync.apply(workspace, "purged", graph("home")) == "held"
        assert sync.reviews()[0]["reason"] == "note_unavailable"
        assert sync.registry.list_workspace_note_memberships(native)[1] == 0
        assert sync.notes_db.research_note_rows(["note-1"])["note-1"]["keywords"] == []


def test_shared_tags_follow_both_acknowledged_clean_links_but_hold_sibling_edits(
    tmp_path,
):
    a, b = str(uuid4()), str(uuid4())
    with device(tmp_path, a, enroll=True) as (sync, _):
        sync.workspace.apply(
            b, "b-workspace", dict(v=1, name="Second", description="", archived=False)
        )
        assert sync.apply(a, "a1", graph("old")) == "applied"
        assert sync.apply(b, "b1", graph("old")) == "applied"
        assert sync.apply(a, "a2", graph("new"), lineage=("a1", True)) == "applied"
        assert sync.notes_db.research_note_rows(["note-1"])["note-1"]["keywords"] == [
            "new"
        ]
        assert sync.outgoing(b)["record"] == graph("new")
        # The sibling still has an unacknowledged publication. Updating again would
        # overwrite data that its own home baseline has never described.
        assert sync.apply(a, "a3", graph("third"), lineage=("a2", True)) == "held"
        assert sync.reviews()[0]["reason"] == "shared_note_metadata"
        assert sync.notes_db.research_note_rows(["note-1"])["note-1"]["keywords"] == [
            "new"
        ]


def test_native_and_detached_v12_upgrade_preserves_existing_memberships(
    tmp_path, monkeypatch
):
    from shutil import copyfile
    from threading import Event

    from tldw_chatbook.Backup_Recovery.sqlite_validation import validate_candidate
    from tldw_chatbook.DB.recovery_operations import recovery_adapters

    source = tmp_path / "v12.db"
    with monkeypatch.context() as config:
        config.setattr(WorkspaceDB, "_CURRENT_SCHEMA_VERSION", 12)
        db = WorkspaceDB(source)
        service = LocalWorkspaceRegistryService(db)
        work = service.create_workspace(workspace_id="research-work", name="Research")
        with db.transaction() as conn:
            # The columns this release wrote, before v17 added output metadata.
            conn.execute(
                """INSERT INTO workspace_memberships
                   (membership_id,workspace_id,item_type,item_id,role,transfer_policy,created_at)
                   VALUES('retained-link',?,'note','retained','note','reference','2026-01-01')""",
                (work.workspace_id,),
            )
        assert db.get_schema_version() == 12
        db.close()
    candidate = tmp_path / "detached.db"
    copyfile(source, candidate)
    owner = next(a for a in recovery_adapters() if a.owner_id == "db.workspaces")
    assert validate_candidate(owner, candidate, Event(), migrate=True) == ()
    for db_path in (source, candidate):
        upgraded = WorkspaceDB(db_path)
        try:
            assert upgraded.get_schema_version() == WorkspaceDB._CURRENT_SCHEMA_VERSION
            registry = LocalWorkspaceRegistryService(upgraded)
            (kept,), _ = registry.list_workspace_note_memberships(work.workspace_id)
            assert (kept.membership_id, kept.item_id) == ("retained-link", "retained")
        finally:
            upgraded.close()


def test_confirmed_purge_retires_staged_relation_and_preserves_other_notes(tmp_path):
    workspace = str(uuid4())
    with device(tmp_path, workspace, enroll=True) as (sync, native):
        assert sync.apply(workspace, "h1", graph("tag")) == "applied"
        sync.notes_db.link_note_to_keyword("note-1", sync.notes_db.add_keyword("new"))
        staged = sync.outgoing(workspace)
        assert staged["record"] == graph("new", "tag")
        with sync.notes_db.transaction(immediate=True) as notes:
            notes.execute("""INSERT INTO note_sync_purge_scopes
                (scope_id,server_profile_id,authenticated_principal_id,dataset_id,authority_id,owner_id,
                dataset_generation,verified_dev,verified_ino,verified_generation,verified_device_id)
                VALUES(1,'home','alice','ds','authority','alice','gen',1,2,'gen','device')""")
            notes.execute("INSERT INTO note_sync_purges VALUES(1,'purge',1)")
            notes.execute(
                "INSERT INTO note_sync_purge_items VALUES(1,'purge','note-1','event-1','note-1')"
            )
            notes.execute("DELETE FROM notes WHERE id='note-1'")
            notes.execute(
                "DELETE FROM note_sync_replica_heads WHERE object_id='note-1'"
            )
            notes.execute(
                "DELETE FROM note_sync_replica_receipts WHERE object_id='note-1'"
            )
        other = envelope(2, object_id="other", object_revision=1)
        assert replica(sync.notes_db).apply_note_envelope(other)["status"] == "applied"
        sync.registry.link_membership(
            native, item_type="note", role="note", item_id="other"
        )
        fresh = sync.outgoing(workspace)
        assert [entry["note_id"] for entry in fresh["record"]["notes"]] == ["other"]
        assert fresh["mutation_id"] != staged["mutation_id"]
        assert [
            m.item_id for m in sync.registry.list_workspace_note_memberships(native)[0]
        ] == ["other"]
        assert sync.notes_db.get_note_by_id("note-1") is None


def test_workspace_message_proof_required_for_apply_and_replay(tmp_path):
    from tldw_chatbook.Sync_Interop.reading_contract import ReadingBookmarkHold
    from tldw_chatbook.Sync_Interop.research_chat_contract import portable_id
    from tldw_chatbook.Workspaces.research_chat_sync import ResearchChatSync

    workspace = str(uuid4())
    with device(tmp_path, workspace, enroll=True) as (sync, native):
        chat = ResearchChatSync(
            sync.registry,
            "home",
            "chat-install",
            lambda: None,
            workspace_key="workspaces",
            chat_db=sync.notes_db,
        )
        sync.chat_owner = chat
        sync.notes_db.add_conversation(
            dict(
                id="thread", title="Scoped", scope_type="workspace", workspace_id=native
            )
        )
        sync.notes_db.add_message(
            dict(id="second", conversation_id="thread", sender="user", content="Hello")
        )
        item = graph("field")
        item["notes"][0]["messages"] = ["second"]
        assert sync.apply(workspace, "link", item) == "held"
        assert sync.registry.list_workspace_note_memberships(native)[1] == 0
        chat.select()
        thread = portable_id("thread")
        assert chat.local_page("") == [thread]
        staged_chat = chat.outgoing(thread)
        assert sync.apply(workspace, "link", item) == "held"
        chat.acknowledge(staged_chat, "chat1")
        assert sync.apply(workspace, "link", item) == "applied"
        keywords = sync.notes_db.research_note_rows(["note-1"])["note-1"]["keywords"]
        assert sorted(keywords) == ["field", "research-message-id:c2Vjb25k"]
        assert sync.outgoing(workspace) is None
        sync.notes_db.link_note_to_keyword("note-1", sync.notes_db.add_keyword("new"))
        staged = sync.outgoing(workspace)
        assert staged["record"]["notes"][0]["messages"] == ["second"]
        sync.notes_db.soft_delete_message("second", expected_version=1)
        with pytest.raises(ReadingBookmarkHold, match="message_unavailable"):
            sync.outgoing(workspace)
        assert sync.registry.list_workspace_note_memberships(native)[1] == 1
