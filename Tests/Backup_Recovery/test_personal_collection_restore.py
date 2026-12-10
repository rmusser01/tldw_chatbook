"""Historical migration and detached capture of native and recovery-only Collections."""

from contextlib import closing
import sqlite3
from threading import Event

import pytest

from Tests.Backup_Recovery.test_collections_provenance_owner import _adapter, _legacy
from Tests.Backup_Recovery.test_core_owners import application_authority
from Tests.Library.test_personal_collections import (
    open_library,
    populate_legacy,
    sync_owner,
)
from tldw_chatbook.Backup_Recovery.models import StorageItem
from tldw_chatbook.Backup_Recovery.sqlite_validation import validate_candidate
from tldw_chatbook.Library.collections_legacy_recovery import LegacyCollectionsRecovery
from tldw_chatbook.Library.collections_capture_service import (
    build_local_capture_authority,
)
from tldw_chatbook.Sync_Interop.personal_collection_contract import new_record


@pytest.mark.parametrize("route", ["native", "detached"])
def test_v7_migrates_without_copying_or_selecting_personal_collections(tmp_path, route):
    from tldw_chatbook.DB.recovery_core_schema import (
        COLLECTIONS_V4_TO_V5_SQL,
        COLLECTIONS_V5_TO_V6_SQL,
        COLLECTIONS_V6_TO_V7_SQL,
    )

    path = tmp_path / "old.sqlite"
    _legacy(path)
    with closing(sqlite3.connect(path)) as conn:
        for statement in (
            *COLLECTIONS_V4_TO_V5_SQL,
            *COLLECTIONS_V5_TO_V6_SQL,
            *COLLECTIONS_V6_TO_V7_SQL,
        ):
            conn.execute(statement)
        conn.execute(
            "INSERT INTO reading_bookmark_bindings VALUES('local:test','existing home')"
        )
        conn.execute(
            "INSERT INTO reading_content_selections VALUES('local:test','previously selected')"
        )
        conn.commit()
    adapter = _adapter()
    assert adapter.validate(path) == ()
    if route == "detached":
        assert validate_candidate(adapter, path, Event(), migrate=True) == ()
    library = open_library(path)
    try:
        assert library.db.get_schema_version() == 8
        assert not sync_owner(library).selected()
        assert library.list_page()["items"] == []
        assert library.preview_legacy()["collections"][0]["name"] == "Before upgrade"
        with library.db.read_transaction() as conn:
            assert tuple(
                conn.execute("SELECT * FROM reading_content_selections").fetchone()
            ) == ("local:test", "previously selected")
    finally:
        library.db.close()
    assert adapter.validate(path) == ()


def test_detached_restore_retains_import_history_reviews_receipts_and_original_export(
    tmp_path, monkeypatch
):
    from tldw_chatbook.Library.collections_capture_models import CaptureSaveRequest
    from tldw_chatbook.Library.personal_collection_targets import (
        PersonalCollectionTargets,
    )
    from tldw_chatbook.Library.reading_bookmark_owner import ReadingBookmarkOwner

    source = tmp_path / "collections.sqlite"
    original_capture = build_local_capture_authority(
        str(tmp_path.resolve()), str(source.resolve())
    ).key
    library = open_library(source, authority_key=original_capture)
    when = "2026-12-10T12:00:00Z"
    scope = dict(
        server="server",
        principal="account",
        dataset="dataset",
        binding="home",
        selection_key="installation",
        bookmark_binding="reading-home",
    )
    try:
        populate_legacy(library)
        original = (
            LegacyCollectionsRecovery(library.db, clock=lambda: when)
            .export_json(
                tmp_path / "original.json",
                overwrite_identity=None,
            )
            .read_bytes()
        )
        witness = library.preview_legacy()["witness"]
        assert library.import_legacy(witness)["imported"] == 2
        sync = sync_owner(library)
        sync.select()
        capture = library.repository.save_capture(
            CaptureSaveRequest(original_capture, "https://example.org/restore")
        ).capture
        bookmark = ReadingBookmarkOwner(
            library.repository, "reading-home", lambda: None
        )
        bookmark.bind()
        capture_id = capture.identity.capture_id
        sending = bookmark.outgoing(capture_id)
        bookmark.acknowledge(sending, "reading-head")
        library.targets = PersonalCollectionTargets(
            original_capture, lambda: scope, None, None
        )
        assert library.resolve_legacy_target("bookmark", capture_id) == {
            "domain": "reading.bookmark",
            "object": sending["id"],
        }
        [a, b] = library.list_page()["items"]
        accepted = sync.outgoing(a["id"])
        sync.acknowledge(accepted, "head-a")
        library.replace(
            a["id"], a["revision"], {**a["record"], "name": "Unsent change"}
        )
        pending = sync.outgoing(a["id"])
        assert (
            sync.apply(b["id"], "first-home-version", new_record("Home edit")) == "held"
        )
        reviews = sync.reviews()
        records = library.list_page()
    finally:
        library.db.close()
    stage = tmp_path / "stage"
    stage.mkdir(mode=0o700)
    restored = stage / "restored.sqlite"
    adapter = _adapter()
    authority = application_authority(tmp_path, source, monkeypatch)
    item = StorageItem(
        "db.library_collections",
        "profile:test:db.library_collections",
        source,
        "included",
        (),
    )
    with (
        authority.maintenance(("core", "bootstrap.unbound"), 1) as session,
        session.capture_scope((source,), stage),
    ):
        adapter.capture(item, restored, Event())
        assert adapter.validate_dependencies(item, restored, {}) == ()
        adapter.relocate(restored, {})
        assert validate_candidate(adapter, restored, Event(), migrate=True) == ()
    profile = tmp_path / "restored-profile"
    profile.mkdir(mode=0o700)
    application_authority(profile, restored, monkeypatch)
    restored_capture = build_local_capture_authority(
        str(profile.resolve()), str(restored.resolve())
    ).key
    assert original_capture != restored_capture
    library = open_library(restored, authority_key=restored_capture)
    try:
        assert library.list_page() == records
        assert library.import_legacy(witness)["already_imported"] == 2
        assert (
            library.import_legacy(library.preview_legacy()["witness"])["imported"] == 0
        )
        assert (
            LegacyCollectionsRecovery(library.db, clock=lambda: when)
            .export_json(
                tmp_path / "after.json",
                overwrite_identity=None,
            )
            .read_bytes()
            == original
        )
        sync = sync_owner(library)
        assert not sync.selected()
        with pytest.raises(ValueError, match="not selected"):
            sync.outgoing(a["id"])
        assert not sync_owner(library, installation="new").selected()
        assert not sync_owner(library, home="another-home").can_bind()
        sync.select()
        library.targets = PersonalCollectionTargets(
            restored_capture, lambda: scope, None, None
        )
        assert library.resolve_legacy_target("bookmark", capture_id) is None
        sync.acknowledge(accepted, "head-a")
        assert sync.outgoing(a["id"]) == pending
        [old], [current] = reviews, sync.reviews()
        assert {k: v for k, v in old.items() if k != "witness"} == {
            k: v for k, v in current.items() if k != "witness"
        }
        assert old["witness"] != current["witness"]
        sync.acknowledge(pending, "head-b")
        assert sync.outgoing(a["id"]) is None
    finally:
        library.db.close()


def test_corrupt_native_content_and_foreign_keys_still_block_detached_restore(tmp_path):
    path = tmp_path / "bad.sqlite"
    library = open_library(path)
    try:
        item = library.create(new_record("Desk"))
        sync = sync_owner(library)
        sync.select()
        accepted = sync.outgoing(item["id"])
        sync.acknowledge(accepted, "head")
    finally:
        library.db.close()
    adapter = _adapter()
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("UPDATE personal_collection_items SET record_json='{}'")
        conn.commit()
    assert adapter.validate(path) == ("invalid_sqlite_integrity",)
    assert validate_candidate(adapter, path, Event(), migrate=True) == (
        "invalid_sqlite_integrity",
    )
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("DELETE FROM personal_collection_items")
        conn.commit()
    assert adapter.validate(path) == ("invalid_domain_reference",)


def test_missing_home_review_remains_actionable_after_detached_validation(tmp_path):
    path = tmp_path / "missing-home.sqlite"
    library = open_library(path)
    try:
        item = library.create(new_record("Retained locally"))
        sync = sync_owner(library)
        sync.select()
        sync.acknowledge(sync.outgoing(item["id"]), "accepted")
        assert sync.review_missing(set()) == {item["id"]}
    finally:
        library.db.close()
    assert validate_candidate(_adapter(), path, Event(), migrate=True) == ()
    reopened = open_library(path)
    try:
        sync = sync_owner(reopened)
        [review] = sync.reviews()
        assert review["head"] is None and review["record"] is None
        assert sync.resolve(item["id"], None, review["witness"], "local") == "applied"
        assert sync.outgoing(item["id"])["record"] == item["record"]
    finally:
        reopened.db.close()


def test_sole_existing_library_namespace_is_retained_and_ambiguous_owners_fail_closed(
    tmp_path,
):
    from uuid import uuid4
    from tldw_chatbook.Library.personal_collections import PersonalCollections, encode

    path = tmp_path / "scoped.sqlite"
    library = open_library(path, authority_key="local:relocated")
    try:
        record = new_record("Existing")
        uid = str(uuid4())
        with library.db.transaction() as conn:
            conn.execute(
                "INSERT INTO personal_collection_items VALUES('local:original',?,1,?)",
                (uid, encode(record)),
            )
            conn.execute(
                "INSERT INTO personal_collection_bindings VALUES('local:original','original-home')"
            )
            conn.execute(
                "INSERT INTO personal_collection_selections VALUES('local:original','previous-installation')"
            )
        reopened = PersonalCollections(library.repository)
        assert reopened.get(uid)["record"] == record
        assert not sync_owner(reopened, home="foreign-home").can_bind()
        assert not sync_owner(
            reopened, home="original-home", installation="previous-installation"
        ).selected()
        with library.db.transaction() as conn:
            conn.execute(
                "INSERT INTO personal_collection_bindings VALUES('local:foreign','foreign-home')"
            )
        with pytest.raises(ValueError, match="multiple"):
            reopened.create(new_record("Must not be added"))
        with pytest.raises(ValueError, match="multiple"):
            PersonalCollections(library.repository).list_page()
    finally:
        library.db.close()
    assert _adapter().validate(path) == ("invalid_sqlite_integrity",)


@pytest.mark.parametrize(
    "field",
    [
        "pending_uuid",
        "accepted_uuid",
        "expected_head",
        "review_head",
        "missing_head",
        "too_long_head",
        "control_in_head",
    ],
)
def test_detached_restore_rejects_malformed_personal_sync_metadata(tmp_path, field):
    path = tmp_path / "metadata.sqlite"
    library = open_library(path)
    try:
        item = library.create(new_record("Desk"))
        sync = sync_owner(library)
        sync.select()
        sync.acknowledge(sync.outgoing(item["id"]), "accepted")
        library.replace(
            item["id"], item["revision"], {**item["record"], "name": "Newer"}
        )
        sync.outgoing(item["id"])
        with library.db.transaction() as conn:
            if field == "pending_uuid":
                conn.execute(
                    "UPDATE personal_collection_sync SET pending_id='not-an-accepted-mutation-uuid'"
                )
            elif field == "accepted_uuid":
                conn.execute(
                    "UPDATE personal_collection_receipts SET mutation_id='also-invalid'"
                )
            elif field == "expected_head":
                conn.execute(
                    "UPDATE personal_collection_receipts SET expected_head=?",
                    ("a" * 257,),
                )
            elif field == "review_head":
                conn.execute(
                    "INSERT INTO personal_collection_reviews SELECT authority_key,collection_id,'',record_json,revision,'independent_edits' "
                    "FROM personal_collection_items"
                )
            else:
                invalid = {
                    "missing_head": "",
                    "too_long_head": "a" * 257,
                    "control_in_head": "abc\ndef",
                }[field]
                conn.execute(
                    "UPDATE personal_collection_receipts SET head=?", (invalid,)
                )
                conn.execute("UPDATE personal_collection_sync SET head=?", (invalid,))
    finally:
        library.db.close()
    assert _adapter().validate(path) == ("invalid_sqlite_integrity",)
    assert validate_candidate(_adapter(), path, Event(), migrate=True) == (
        "invalid_sqlite_integrity",
    )
