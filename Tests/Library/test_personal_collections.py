import json
from pathlib import Path
from uuid import uuid4

import pytest

from tldw_chatbook.DB.Library_Collections_DB import LibraryCollectionsDB
from tldw_chatbook.Library.collections_capture_repository import (
    CollectionsCaptureRepository,
)
from tldw_chatbook.Library.personal_collections import (
    PersonalCollectionChanged,
    PersonalCollections,
)
from tldw_chatbook.Sync_Interop.personal_collection_contract import (
    new_member,
    new_record,
)


def open_library(path, *, authority_key="local:test"):
    return PersonalCollections(
        CollectionsCaptureRepository(
            LibraryCollectionsDB(path), authority_key=authority_key
        )
    )


def sync_owner(library, home="home", installation="installation"):
    return library.for_sync(home, installation, lambda: None)


@pytest.fixture
def library(tmp_path):
    library = open_library(tmp_path / "collections.sqlite")
    yield library
    library.db.close()


def populate_legacy(library):
    fixture = (
        Path(__file__).parents[1]
        / "Sync_Interop/fixtures/legacy_collections_export_v1.json"
    )
    source = json.loads(fixture.read_text())
    with library.db.transaction() as conn:
        conn.executemany(
            "INSERT INTO library_collections VALUES (?,?,?,?,?,?)",
            [tuple(row.values()) for row in source["collections"]],
        )
        conn.executemany(
            "INSERT INTO library_collection_items VALUES (?,?,?,?,?,?)",
            [tuple(row.values()) for row in source["memberships"]],
        )
    return source


def test_conditional_edits_preserve_same_names_member_order_and_archive(library):
    first = library.create(new_record("Desk"))
    second = library.create(new_record("Desk"))
    assert first["id"] != second["id"]
    members = [new_member("note", "A"), new_member("other", "B")]
    changed = library.replace(
        first["id"], first["revision"], {**first["record"], "members": members[::-1]}
    )
    assert library.get(first["id"]) == changed
    assert library.get(second["id"]) == second
    with pytest.raises(PersonalCollectionChanged):
        library.replace(first["id"], first["revision"], first["record"])
    archived = library.replace(
        first["id"],
        changed["revision"],
        {**changed["record"], "archived": True, "members": members[:1]},
    )
    restored = library.replace(
        first["id"], archived["revision"], {**archived["record"], "archived": False}
    )
    assert restored["record"]["members"] == members[:1]
    assert library.list_page(limit=1, offset=1)["total"] == 2


def test_page_stops_before_next_document_exceeds_the_byte_budget(library, monkeypatch):
    from tldw_chatbook.Library import personal_collections

    record = new_record("Desk", "🌿" * 100)
    ids = sorted(library.create(record)["id"] for _ in range(3))
    size = len(personal_collections.encode(record).encode("utf-8"))
    monkeypatch.setattr(personal_collections, "MAX_BYTES", 2 * size)
    first = library.list_page()
    second = library.list_page(offset=len(first["items"]))
    assert [i["id"] for i in first["items"]] == ids[:2]
    assert [i["id"] for i in second["items"]] == ids[2:]
    assert first["total"] == second["total"] == 3
    monkeypatch.setattr(personal_collections, "MAX_BYTES", size)
    assert [i["id"] for i in library.list_page()["items"]] == ids[:1]


def test_reviewed_import_is_explicit_stale_safe_and_repeatable_after_edits(library):
    populate_legacy(library)
    preview = library.preview_legacy()
    assert [row["name"] for row in preview["collections"]] == ["Retired", "Active"]
    assert library.list_page()["total"] == 0
    with library.db.transaction() as conn:
        conn.execute(
            "UPDATE library_collection_items SET source_id='new-private-id' WHERE membership_id='member-z'"
        )
    with pytest.raises(PersonalCollectionChanged):
        library.import_legacy(preview["witness"])
    assert library.list_page()["total"] == 0
    preview = library.preview_legacy()
    assert library.import_legacy(preview["witness"]) == dict(
        imported=2, already_imported=0, unsupported=0, linked=0
    )
    items = {item["record"]["name"]: item for item in library.list_page()["items"]}
    assert items["Retired"]["record"]["archived"]
    active = items["Active"]
    assert [member["title"] for member in active["record"]["members"]] == [
        "Stored Note title",
        "Stored Media title",
    ]
    assert not any(member["target"] for member in active["record"]["members"])
    assert "new-private-id" not in json.dumps(items)
    changed = library.replace(
        active["id"],
        active["revision"],
        {**active["record"], "name": "Changed", "members": []},
    )
    assert library.import_legacy(preview["witness"])["already_imported"] == 2
    assert library.get(active["id"]) == changed
    assert library.list_page()["total"] == 2


def test_durable_writes_receipts_and_aba_native_revision(tmp_path):
    path = tmp_path / "owner.sqlite"
    library = open_library(path)
    sync = sync_owner(library)
    assert sync.can_bind() and not sync.selected()
    sync.select()
    item = library.create(new_record("Local"))
    uid, original = item["id"], item["record"]
    staged = sync.outgoing(uid)
    library.replace(uid, 1, {**original, "name": "Edit"})
    library.replace(uid, 2, original)
    library.db.close()
    library = open_library(path)
    try:
        sync = sync_owner(library)
        assert sync.selected()
        assert not sync_owner(library, installation="another").selected()
        assert not sync_owner(library, home="other").can_bind()
        assert sync.outgoing(uid) == staged
        sync.acknowledge(staged, "1")
        sync.acknowledge(staged, "1")
        assert sync.apply(uid, "1", original) == "unchanged"
        assert sync.apply(uid, "2", {**original, "name": "Home"}) == "held"
        [review] = sync.reviews()
        assert review["local_revision"] == 3 and review["local"] == original
        assert sync.resolve(uid, "2", review["witness"], "local") == "applied"
        request = sync.outgoing(uid)
        assert request["expected_head"] == "2" and request["record"] == original
        sync.acknowledge(request, "3")
        assert sync.outgoing(uid) is None
        assert sync.apply(uid, "2", review["record"]) != "applied"
        assert library.get(uid)["record"] == original
    finally:
        library.db.close()


def test_first_link_same_id_needs_a_choice_even_with_equal_content(library):
    sync = sync_owner(library)
    sync.select()
    item = library.create(new_record("Desk"))
    uid, record = item["id"], item["record"]
    sync.outgoing(uid)
    assert sync.apply(uid, "old", record) == "held"
    [review] = sync.reviews()
    assert review["reason"] == "identity_collision"
    library.replace(uid, 1, {**record, "name": "Other"})
    library.replace(uid, 2, record)
    assert sync.resolve(uid, "old", review["witness"], "home") == "held"
    assert sync.apply(uid, "new", {**record, "description": "From home"}) == "held"
    [current] = sync.reviews()
    assert current["witness"] != review["witness"]
    assert sync.resolve(uid, "old", review["witness"], "home") == "held"
    assert sync.resolve(uid, "new", current["witness"], "home") == "applied"
    assert library.get(uid)["record"] == current["record"]
    assert sync.outgoing(uid) is None
    other = str(uuid4())
    assert sync.apply(other, "1", record) == "applied"
    assert library.get(other)["record"] == record


def test_reviewed_linking_preserves_edits_removals_and_aba(library):
    from contextlib import nullcontext

    class Targets:
        scope = None
        available = False

        def retain(self):
            return nullcontext(self)

        def resolve(self, conn, kind, local_id):
            return (
                {"domain": "notes.note", "object": "verified-" + local_id}
                if self.available
                else None
            )

        def check(self):
            pass

    targets = Targets()
    library.targets = targets
    with library.db.transaction() as conn:
        conn.execute(
            "INSERT INTO library_collections VALUES ('v1', 'Desk', '', '2000-01-01', '2000-01-01', NULL)"
        )
        conn.executemany(
            "INSERT INTO library_collection_items VALUES (?,'v1','note',?,?,'2000-01-01')",
            [(f"member-{i}", str(i), str(i)) for i in range(5)],
        )
    first = library.preview_legacy()
    library.import_legacy(first["witness"])
    [item] = library.list_page()["items"]
    uid, original = item["id"], item["record"]
    members = original["members"]
    targets.available = True
    before = library.preview_legacy()
    assert before["collections"][0]["linkable"] == 5
    # A native ABA changes the revision, and a member ABA permanently records the user's edit.
    library.replace(
        uid,
        1,
        {**original, "members": [{**members[0], "title": "Edited"}, *members[1:]]},
    )
    library.replace(uid, 2, original)
    with pytest.raises(PersonalCollectionChanged):
        library.import_legacy(before["witness"])
    library.replace(
        uid,
        3,
        {
            **original,
            "description": "User description",
            "members": [members[4], members[3], members[0], members[1]],
        },
    )
    # Replacing the original source identity must not redirect the imported reference.
    with library.db.transaction() as conn:
        conn.execute(
            "UPDATE library_collection_items SET source_id='changed' WHERE membership_id='member-1'"
        )
    preview = library.preview_legacy()
    assert preview["collections"][0]["linkable"] == 2
    assert library.import_legacy(preview["witness"]) == dict(
        imported=0, already_imported=1, unsupported=0, linked=2
    )
    saved = library.get(uid)
    assert saved["record"]["description"] == "User description"
    assert [m["id"] for m in saved["record"]["members"]] == [
        members[i]["id"] for i in [4, 3, 0, 1]
    ]
    assert [m["target"] for m in saved["record"]["members"]] == [
        {"domain": "notes.note", "object": "verified-4"},
        {"domain": "notes.note", "object": "verified-3"},
        None,
        None,
    ]
    assert library.import_legacy(preview["witness"])["linked"] == 0
    user_changed = {
        **saved["record"],
        "members": [{**m, "target": None} for m in saved["record"]["members"]],
    }
    library.replace(uid, saved["revision"], user_changed)
    assert library.preview_legacy()["collections"][0]["linkable"] == 0


def test_unrepresentable_legacy_remains_recoverable_without_partial_collection(library):
    populate_legacy(library)
    with library.db.transaction() as conn:
        conn.execute(
            "UPDATE library_collection_items SET created_at='unknown original' WHERE collection_id='list-z'"
        )
    preview = library.preview_legacy()
    assert [r["status"] for r in preview["collections"]] == ["available", "unsupported"]
    result = library.import_legacy(preview["witness"])
    assert (result["imported"], result["unsupported"]) == (1, 1)
    assert library.list_page()["total"] == 1
    with library.db.read_transaction() as conn:
        assert (
            conn.execute(
                "SELECT count(*) FROM library_collection_items WHERE created_at='unknown original'"
            ).fetchone()[0]
            == 2
        )


@pytest.mark.bootstrap_profile
def test_import_resolves_only_acknowledged_targets_in_the_selected_product_scopes(
    library, tmp_path
):
    from hashlib import sha256
    from Tests.Sync_Interop.test_notes_replica_repository import envelope, replica
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
    from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase
    from tldw_chatbook.DB.chachanotes_chat_capture import physical_identity
    from tldw_chatbook.Library.collections_capture_models import CaptureSaveRequest
    from tldw_chatbook.Library.personal_collection_targets import (
        PersonalCollectionTargets,
    )
    from tldw_chatbook.Library.reading_bookmark_owner import ReadingBookmarkOwner
    from tldw_chatbook.Sync_Interop import media_originals

    notes = CharactersRAGDB(tmp_path / "notes.db", client_id="device")
    media = MediaDatabase(str(tmp_path / "media.db"), "device")
    try:
        scope = dict(
            server="home",
            principal="alice",
            dataset="ds",
            binding="bound-home",
            selection_key="device",
            bookmark_binding="bookmark-home",
        )
        library.targets = PersonalCollectionTargets(
            library.capture_authority, lambda: dict(scope), notes, media
        )
        sync_owner(library, home="bound-home", installation="device").select()
        assert replica(notes).apply_note_envelope(envelope())["status"] == "applied"
        media_id, media_uid, _ = media.add_media_with_keywords(
            title="Article",
            media_type="document",
            content="local",
        )
        media_scope = sha256(
            json.dumps(("home", "alice", "ds"), separators=(",", ":")).encode()
        ).hexdigest()
        media_originals._bind(media, media_scope, lambda: None)
        with media.transaction() as conn:
            media_originals._receipt(conn, media_uid, 1, "accepted-media")
        capture = library.repository.save_capture(
            CaptureSaveRequest(library.capture_authority, "https://example.org/item")
        ).capture
        bookmarks = ReadingBookmarkOwner(
            library.repository, "bookmark-home", lambda: None
        )
        bookmarks.bind()
        request = bookmarks.outgoing(capture.identity.capture_id)
        conversation = notes.add_conversation({"title": "Chat"})
        with notes.transaction() as conn:
            conn.execute(
                "INSERT INTO chat_sync_binding(singleton,server_profile_id,authenticated_principal_id,dataset_id,device_id,source_dev,source_ino) "
                "VALUES (1,'home','alice','ds','device',?,?)",
                physical_identity(notes.db_path_str),
            )
            conn.execute(
                "INSERT INTO chat_sync_heads VALUES('chat.conversation',?,1,1,'hash',1,'local',0)",
                (conversation,),
            )
            conn.execute(
                "INSERT INTO chat_sync_receipts VALUES(1,'event','chat.conversation',?,1,'fp')",
                (conversation,),
            )
        with library.db.transaction() as conn:
            conn.execute(
                "INSERT INTO library_collections VALUES ('v1', 'Desk', '', '2000-01-01', '2000-01-01', NULL)"
            )
            conn.executemany(
                "INSERT INTO library_collection_items VALUES (?,'v1',?,?,?,'2000-01-01')",
                [
                    (str(n), kind, local, kind)
                    for n, (kind, local) in enumerate(
                        [
                            ("note", "note-1"),
                            ("media", str(media_id)),
                            ("conversation", conversation),
                            ("bookmark", capture.identity.capture_id),
                            ("unrecognized", "private-source"),
                        ]
                    )
                ],
            )
        targets = lambda: [
            m["target"] for m in library.preview_legacy()["collections"][0]["members"]
        ]
        assert targets() == [
            {"domain": "notes.note", "object": "note-1"},
            {"domain": "media.item", "object": media_uid},
            {"domain": "chat.conversation", "object": conversation},
            None,
            None,
        ]
        bookmarks.acknowledge(request, "bookmark-head")
        assert targets()[3] == {"domain": "reading.bookmark", "object": request["id"]}
        scope.update(bookmark_binding="another-home")
        assert targets()[3] is None
        scope.update(principal="another-person")
        assert targets() == [None] * 5
        scope.update(principal="alice", selection_key="new-device")
        assert targets() == [None] * 5
    finally:
        notes.close_connection()
        media.close_connection()
