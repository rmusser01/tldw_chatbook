"""Native Prompt and Recipe sync with real SQLite, native history, and offline edits."""

from __future__ import annotations

import json
import shutil
import sqlite3
from threading import Event
from uuid import uuid4

import pytest

from tldw_chatbook.DB.Prompts_DB import (
    DatabaseError,
    ExpectedVersionConflictError,
    PromptsDatabase,
)
from tldw_chatbook.Prompt_Management.prompt_scope_service import (
    LocalPromptService,
    PromptScopeService,
)
from tldw_chatbook.Prompt_Management.prompt_sync import PromptSync
from tldw_chatbook.Sync_Interop.reading_contract import ReadingBookmarkHold


@pytest.fixture
def db(tmp_path):
    database = PromptsDatabase(tmp_path / "prompts.db", "desktop")
    yield database
    database.close()


def owner(db, *, binding="personal", selection="desktop"):
    return PromptSync(db, binding, selection, lambda: None)


def record(**changes):
    return {
        "v": 1,
        "name": "Morning recipe",
        "author": "",
        "details": None,
        "system_prompt": None,
        "user_prompt": "",
        "prompt_format": "structured",
        "prompt_schema_version": 2,
        "artifact_type": "recipe",
        "prompt_definition": ' { "blocks" : [ {"key":"a"}, {"key":"b"} ] }\r\n',
        "keywords": ["Atlas", "coast"],
        "deleted": False,
        **changes,
    }


def test_enrollment_and_native_commit_freeze_every_keyword_change(db, tmp_path):
    sync = owner(db)
    prompt_id, uid, _ = db.add_prompt(
        "One", None, "", system_prompt="", user_prompt=None, keywords=["old"]
    )
    _, other, _ = db.add_prompt("Two", "", None, keywords=["old"])
    _, mixin, _ = db.add_prompt("Local mix-in", None, None, artifact_type="mixin")
    assert sync.can_bind() and not sync.selected()
    assert (
        db.get_connection()
        .execute("SELECT count(*) FROM prompt_sync_sources")
        .fetchone()[0]
        == 0
    )
    with pytest.raises(ValueError, match="enrolled"):
        sync.outgoing(uid)
    sync.select()
    assert sync.local_page("") == sorted([uid, other])
    assert sync.outgoing(mixin) is None
    request = sync.outgoing(uid)
    assert request["record"] == record(
        name="One",
        author=None,
        details="",
        system_prompt="",
        user_prompt=None,
        prompt_format="legacy",
        prompt_schema_version=None,
        artifact_type="prompt",
        prompt_definition=None,
        keywords=["old"],
    )
    other_request = sync.outgoing(other)
    sync.acknowledge(other_request, "other-1")
    assert db.soft_delete_keyword("old")
    db.update_keywords_for_prompt(prompt_id, ["new"])
    source = (
        db.get_connection()
        .execute("SELECT * FROM prompt_sync_sources WHERE prompt_uuid=?", (uid,))
        .fetchone()
    )
    assert source["native_version"] == 1
    assert json.loads(source["record_json"])["keywords"] == ["new"]
    assert sync.outgoing(other)["record"]["keywords"] == []
    db.close()
    assert sync.outgoing(uid) == request
    sync.acknowledge(request, "head-1")
    successor = sync.outgoing(uid)
    assert successor["expected_head"] == "head-1"
    assert successor["mutation_id"] != request["mutation_id"]
    assert successor["record"]["keywords"] == ["new"]
    sync.acknowledge(successor, "head-2")
    sync.acknowledge(request, "head-1")
    assert sync.acknowledged_head(uid) == "head-2"
    with pytest.raises(ReadingBookmarkHold):
        sync.acknowledge({**request, "mutation_id": str(uuid4())}, "head-1")
    assert sync.outgoing(uid) is None
    db.close()
    copied = tmp_path / "restored.db"
    shutil.copyfile(tmp_path / "prompts.db", copied)
    recovered = PromptsDatabase(copied, "laptop")
    try:
        another = owner(recovered, selection="laptop")
        assert another.can_bind() and not another.selected()
        with pytest.raises(ValueError, match="enrolled"):
            another.outgoing(uid)
        another.select()
        assert another.acknowledged_head(uid) == "head-2"
        assert not owner(recovered, binding="unrelated").can_bind()
        with pytest.raises(ValueError, match="another home"):
            owner(recovered, binding="unrelated").select()
    finally:
        recovered.close()


def test_reverted_edit_reuses_acknowledged_content_and_preserves_a_later_pending_edit(
    db,
):
    sync = owner(db)
    sync.select()
    pid, uid, _ = db.add_prompt(
        "Revisions", None, "", user_prompt="Original", keywords=["one"]
    )
    first = sync.outgoing(uid)
    sync.acknowledge(first, "first")
    db.update_prompt_by_id(pid, {"user_prompt": "Temporary", "keywords": ["two"]})
    db.update_prompt_by_id(pid, {"user_prompt": "Original", "keywords": ["one"]})
    assert sync.outgoing(uid) is None
    db.close()
    sync = owner(db)
    accepted, latest, pending = (
        db.get_connection()
        .execute(
            "SELECT s.accepted_source_id,n.source_id,s.pending_id FROM prompt_sync_state s "
            "JOIN prompt_sync_sources n USING(prompt_uuid) WHERE s.prompt_uuid=?",
            (uid,),
        )
        .fetchone()
    )
    assert accepted == latest and pending is None
    assert sync.acknowledged_head(uid) == "first"
    db.update_prompt_by_id(pid, {"user_prompt": "Real edit"})
    change = sync.outgoing(uid)
    assert change["expected_head"] == "first"
    assert change["record"] == {**first["record"], "user_prompt": "Real edit"}
    # The second edit might already be on the home despite a lost response.
    db.update_prompt_by_id(pid, {"user_prompt": "Original"})
    assert sync.outgoing(uid) == change
    sync.acknowledge(change, "second")
    revert = sync.outgoing(uid)
    assert revert["expected_head"] == "second" and revert["record"] == first["record"]
    sync.acknowledge(revert, "third")
    assert sync.outgoing(uid) is None
    assert sync.apply(uid, "first", first["record"], lineage=("third", False)) == "held"
    assert sync.reviews()[0]["reason"] == "restored_home"


def test_existing_equal_content_freeze_accepts_only_its_unchanged_head_ack(db):
    sync = owner(db)
    sync.select()
    pid, uid, _ = db.add_prompt("Replayed", "", None, user_prompt="Original")
    first = sync.outgoing(uid)
    sync.acknowledge(first, "original")
    db.update_prompt_by_id(pid, {"user_prompt": "Temporary"})
    db.update_prompt_by_id(pid, {"user_prompt": "Original"})
    # This is the on-disk freeze made for a revert by the earlier owner.
    mutation = str(uuid4())
    with db.transaction(immediate=True) as conn:
        conn.execute(
            "UPDATE prompt_sync_state SET pending_id=?,(pending_source_id,pending_json)="
            "(SELECT source_id,record_json FROM prompt_sync_sources WHERE prompt_uuid=?) WHERE prompt_uuid=?",
            (mutation, uid, uid),
        )
    db.close()
    frozen = sync.outgoing(uid)
    assert frozen == {**first, "expected_head": "original", "mutation_id": mutation}
    db.update_prompt_by_id(pid, {"details": "Newer edit"})
    for forged in (
        {**frozen, "mutation_id": str(uuid4())},
        {**frozen, "expected_head": None},
        {**frozen, "record": {**frozen["record"], "user_prompt": "Different"}},
    ):
        with pytest.raises(ReadingBookmarkHold):
            sync.acknowledge(forged, "original")
        assert sync.outgoing(uid) == frozen
    sync.acknowledge(frozen, "original")
    next_change = sync.outgoing(uid)
    assert next_change["expected_head"] == "original"
    assert next_change["record"]["details"] == "Newer edit"
    assert next_change["mutation_id"] != frozen["mutation_id"]
    sync.acknowledge(first, "original")
    assert sync.outgoing(uid) == next_change
    sync.acknowledge(next_change, "newer")
    assert sync.acknowledged_head(uid) == "newer" and sync.outgoing(uid) is None


def test_inbound_preserves_reader_history_links_mixed_keywords_and_native_undo(db):
    sync = owner(db)
    sync.select()
    uid = str(uuid4())
    original = record(system_prompt="Tidalreference")
    assert sync.apply(uid, "one", original) == "applied"
    service = LocalPromptService(db)
    local = service.get_prompt(uid)
    native_id = local["id"]
    assert local["artifact_type"] == "recipe"
    assert local["prompt_definition"] == original["prompt_definition"]
    assert local["keywords"] == ["Atlas", "coast"]
    assert local["author"] == "" and local["details"] is None
    assert sync.outgoing(uid) is None
    service.create_prompt_collection(
        {"name": "Private group", "prompt_ids": [native_id]}
    )
    replacement = record(
        name="Morning prompt",
        artifact_type="prompt",
        prompt_format="legacy",
        prompt_schema_version=None,
        prompt_definition=None,
        system_prompt=None,
        user_prompt="Newflower",
        keywords=["Atlas"],
    )
    assert sync.apply(uid, "two", replacement, lineage=("one", True)) == "applied"
    assert db.get_prompt_by_uuid(uid)["id"] == native_id
    assert db.get_prompt_history_count(uid) == 2
    conn = db.get_connection()
    assert (
        conn.execute(
            "SELECT count(*) FROM LocalPromptCollectionItems WHERE prompt_id=?",
            (native_id,),
        ).fetchone()[0]
        == 1
    )
    assert (
        conn.execute(
            "SELECT rowid FROM prompts_fts WHERE prompts_fts MATCH 'Newflower'"
        ).fetchone()[0]
        == native_id
    )
    assert (
        conn.execute(
            "SELECT rowid FROM prompts_fts WHERE prompts_fts MATCH 'Tidalreference'"
        ).fetchone()
        is None
    )
    assert sync.apply(uid, "two", replacement, lineage=("two", False)) == "unchanged"
    assert db.get_prompt_history_count(uid) == 2
    assert (
        sync.apply(
            uid, "three", {**replacement, "deleted": True}, lineage=("two", True)
        )
        == "applied"
    )
    tombstone = db.get_prompt_by_uuid(uid, include_deleted=True)
    assert tombstone["deleted"] and db.get_prompt_by_uuid(uid) is None
    assert sync.outgoing(uid) is None
    assert db.restore_deleted_prompt(uid, expected_version=tombstone["version"])[
        "keywords"
    ] == ["Atlas"]
    restored = sync.outgoing(uid)
    assert restored["expected_head"] == "three" and restored["record"] == replacement
    sync.acknowledge(restored, "four")
    assert db.soft_delete_prompt(uid)
    assert sync.outgoing(uid)["record"] == {**replacement, "deleted": True}


def test_colliding_names_and_private_mixins_hold_without_adoption_then_retry(db):
    sync = owner(db)
    sync.select()
    prompt_id, local_uid, _ = db.add_prompt("One", None, None)
    home_uid = str(uuid4())
    assert sync.apply(home_uid, "first", record(name="One")) == "held"
    (blocked,) = sync.reviews()
    assert blocked["reason"] == "name_collision" and not blocked["actionable"]
    assert (
        blocked["local"]["name"] == "One"
        and blocked["record"]["artifact_type"] == "recipe"
    )
    assert sync.resolve(home_uid, "first", blocked["witness"], "home") == "held"
    assert db.get_prompt_by_uuid(home_uid) is None
    request = sync.outgoing(local_uid)
    db.update_prompt_by_id(prompt_id, {"name": "One renamed"})
    assert sync.outgoing(local_uid) == request
    sync.rejected(request)
    renamed = sync.outgoing(local_uid)
    assert (
        renamed["record"]["name"] == "One renamed"
        and renamed["mutation_id"] != request["mutation_id"]
    )
    assert sync.apply(home_uid, "first", record(name="One")) == "applied"
    assert db.get_prompt_by_uuid(local_uid)["name"] == "One renamed"
    assert db.get_prompt_by_uuid(home_uid)["name"] == "One"
    assert sync.reviews() == []
    _, mixin, _ = db.add_prompt("Local insert", None, None, artifact_type="mixin")
    assert sync.apply(mixin, "mixin-head", record()) == "held"
    (blocked,) = sync.reviews()
    assert blocked["reason"] == "unsupported_local_kind" and not blocked["actionable"]
    assert db.get_prompt_by_uuid(mixin)["artifact_type"] == "mixin"


def test_inbound_does_not_rewrite_shared_keyword_spelling(db):
    sync = owner(db)
    sync.select()
    prompt_id, _, _ = db.add_prompt("Local", None, None, keywords=["Atlas"])
    uid = str(uuid4())
    assert sync.apply(uid, "one", record()) == "held"
    (review,) = sync.reviews()
    assert review["reason"] == "keyword_spelling" and not review["actionable"]
    assert db.fetch_keywords_for_prompt(prompt_id) == ["atlas"]
    assert not db.get_prompt_by_uuid(uid)
    assert sync.apply(uid, "two", record(keywords=["atlas", "coast"])) == "applied"
    assert sync.reviews() == [] and db.fetch_keywords_for_prompt(prompt_id) == ["atlas"]


@pytest.mark.asyncio
async def test_local_editor_uses_exact_active_keyword_membership_as_a_write_condition(
    db,
):
    sync = owner(db)
    sync.select()
    uid = str(uuid4())
    original_words = ["Atlas, Coast", "original", "Élan", "élan"]
    assert sync.apply(uid, "one", record(keywords=original_words)) == "applied"
    library = LocalPromptService(db)
    scope = PromptScopeService(local_service=library, server_service=None)
    opened = await scope.get_prompt(mode="local", prompt_identifier=uid)
    assert opened["keywords"] == original_words
    other = PromptsDatabase(db.db_path, "parallel-edit")
    try:
        other.update_keywords_for_prompt(opened["local_id"], ["Atlas, Coast", "new"])
    finally:
        other.close()
    assert library.get_prompt(uid)["version"] == opened["version"]
    update = dict(
        mode="local",
        prompt_identifier=uid,
        details="From editor",
        keywords=["accepted"],
        expected_version=opened["version"],
    )
    for stale in (
        opened["keywords"],
        ["atlas, coast", "new"],
        ["Atlas", "Coast", "new"],
        [],
    ):
        with pytest.raises(ExpectedVersionConflictError):
            await scope.save_prompt(**update, expected_keywords=stale)
    current = library.get_prompt(uid)
    assert current["details"] is None
    assert current["keywords"] == ["Atlas, Coast", "new"]
    assert (
        current["version"] == opened["version"]
        and db.get_prompt_history_count(uid) == 1
    )
    result = await scope.save_prompt(
        **update, expected_keywords=list(reversed(current["keywords"]))
    )
    assert result["details"] == "From editor" and result["keywords"] == ["accepted"]
    assert result["version"] == current["version"] + 1


@pytest.mark.asyncio
async def test_keyword_edit_retains_stored_spellings_and_normalizes_new_entries(db):
    sync = owner(db)
    sync.select()
    uid = str(uuid4())
    original_words = ["Atlas, Coast", "Élan", "élan"]
    assert sync.apply(uid, "one", record(keywords=original_words)) == "applied"
    scope = PromptScopeService(
        local_service=LocalPromptService(db), server_service=None
    )
    detail = await scope.get_prompt(mode="local", prompt_identifier=uid)
    result = await scope.save_prompt(
        mode="local",
        prompt_identifier=uid,
        expected_version=detail["version"],
        expected_keywords=detail["keywords"],
        keywords=[*detail["keywords"], "  North   Shore "],
    )
    expected = ["Atlas, Coast", "north shore", "Élan", "élan"]
    assert (
        result["keywords"] == expected
        and sync.outgoing(uid)["record"]["keywords"] == expected
    )


@pytest.mark.parametrize("structured", [False, True], ids=["legacy", "console-recipe"])
@pytest.mark.parametrize(
    "captured", [False, True], ids=["uncaptured-words", "captured-words"]
)
def test_restoring_native_history_stages_the_authored_snapshot_again(
    db, structured, captured
):
    sync = owner(db)
    sync.select()
    uid = str(uuid4())
    original = record(
        name="  Morning recipe  ",
        artifact_type="prompt",
        prompt_format="legacy",
        prompt_schema_version=None,
        prompt_definition=None,
        system_prompt=None,
        user_prompt="",
        keywords=["Atlas, Coast", "Élan", "élan"],
    )
    if structured:
        original.update(
            artifact_type="recipe",
            prompt_format="structured",
            prompt_schema_version=2,
            prompt_definition=' { "schema_version":2, "kind":"block_recipe", "lanes":'
            '[{"id":"system","blocks":[]},{"id":"user","blocks":[]}] }\r\n',
        )
    assert sync.apply(uid, "first", original) == "applied"
    if not captured:
        with db.transaction() as conn:
            # Older Prompt history recorded the artifact before keyword links were captured.
            conn.execute(
                "UPDATE sync_log SET payload=json_remove(payload, '$.keywords', '$.keywords_captured') "
                "WHERE entity='Prompts' AND entity_uuid=? AND version=1",
                (uid,),
            )
    later_words = ["Later, North", "Élan", "élan"]
    later = {
        **original,
        "name": "Renamed",
        "system_prompt": "",
        "details": "Later",
        "keywords": later_words,
    }
    assert sync.apply(uid, "second", later, lineage=("first", True)) == "applied"
    library = LocalPromptService(db)
    version = next(
        item
        for item in library.list_prompt_versions(uid)["items"]
        if item["version"] == 1
    )
    restored = library.restore_prompt_version(
        uid, change_id=version["change_id"], version=1, expected_version=2
    )
    assert (
        restored["outcome"] == "restored"
        and restored["retained_current_keywords"] is not captured
    )
    change = sync.outgoing(uid)
    assert change["expected_head"] == "second"
    assert change["record"] == (
        original if captured else {**original, "keywords": later_words}
    )


def test_divergent_heads_review_exact_snapshots_and_cannot_rollback_silently(db):
    sync = owner(db)
    sync.select()
    prompt_id, uid, _ = db.add_prompt("Identical", "", None)
    first = sync.outgoing(uid)["record"]
    assert sync.apply(uid, "one", first) == "held"
    (hold,) = sync.reviews()
    assert hold["reason"] == "identity_collision"
    assert sync.resolve(uid, "one", hold["witness"], "local") == "applied"
    assert sync.outgoing(uid) is None
    db.update_prompt_by_id(prompt_id, {"user_prompt": "Desktop"})
    remote = {**first, "user_prompt": "Server"}
    assert sync.apply(uid, "two", remote, lineage=("one", True)) == "held"
    (held,) = sync.reviews()
    assert held["reason"] == "independent_edits"
    assert held["local"]["user_prompt"] == "Desktop" and held["record"] == remote
    db.update_keywords_for_prompt(prompt_id, ["late"])
    assert not sync.reviews()[0]["actionable"]
    assert sync.resolve(uid, "two", held["witness"], "home") == "held"
    assert sync.apply(uid, "two", remote, lineage=("one", True)) == "held"
    (held,) = sync.reviews()
    assert sync.resolve(uid, "two", held["witness"], "local") == "applied"
    chosen = sync.outgoing(uid)
    assert chosen["expected_head"] == "two" and chosen["record"]["keywords"] == ["late"]
    sync.acknowledge(chosen, "three")
    with pytest.raises(ValueError, match="different prompts"):
        sync.apply(uid, "one", remote, lineage=("three", False))
    assert sync.apply(uid, "one", first, lineage=("three", False)) == "held"
    assert sync.reviews()[0]["reason"] == "restored_home"
    assert db.get_prompt_by_uuid(uid)["user_prompt"] == "Desktop"
    assert sync.review_missing(set()) == {uid}
    (held,) = sync.reviews()
    assert held["reason"] == "missing_from_home" and sync.outgoing(uid) is None
    assert sync.resolve(uid, None, held["witness"], "home") == "held"
    assert sync.resolve(uid, None, held["witness"], "local") == "applied"
    republished = sync.outgoing(uid)
    assert (
        republished["expected_head"] is None
        and republished["record"] == chosen["record"]
    )


def test_native_and_receipt_rollback_together_and_runtime_inputs_stay_private(db):
    sync = owner(db)
    sync.select()
    conn = db.get_connection()
    conn.execute(
        "CREATE TRIGGER fail_receipt BEFORE INSERT ON prompt_sync_receipts "
        "BEGIN SELECT RAISE(ABORT,'interrupted receipt'); END"
    )
    uid = str(uuid4())
    with pytest.raises(sqlite3.IntegrityError):
        sync.apply(uid, "one", record())
    assert db.get_prompt_by_uuid(uid) is None
    assert conn.execute("SELECT count(*) FROM sync_log").fetchone()[0] == 0
    assert conn.execute("SELECT count(*) FROM PromptKeywordsTable").fetchone()[0] == 0
    conn.execute("DROP TRIGGER fail_receipt")
    assert sync.apply(uid, "one", record()) == "applied"
    pid = db.get_prompt_by_uuid(uid)["id"]
    db.update_prompt_by_id(pid, {"details": "Earlier shareable edit"})
    frozen = sync.outgoing(uid)
    db.update_prompt_by_id(
        pid, {"prompt_definition": '{"runtime_values":{"secret":"private"}}'}
    )
    assert sync.outgoing(uid) == frozen
    sync.acknowledge(frozen, "one-and-a-half")
    with pytest.raises(ReadingBookmarkHold):
        sync.outgoing(uid)
    assert (
        conn.execute(
            "SELECT record_json FROM prompt_sync_sources WHERE prompt_uuid=?", (uid,)
        ).fetchone()[0]
        is None
    )
    assert '"secret"' in db.get_prompt_by_uuid(uid)["prompt_definition"]
    alternate = record(user_prompt="Remote")
    assert sync.apply(uid, "two", alternate, lineage=("one-and-a-half", True)) == "held"
    (hold,) = sync.reviews()
    assert hold["reason"] == "unsupported_local_record" and not hold["actionable"]
    assert sync.resolve(uid, "two", hold["witness"], "home") == "held"
    assert '"secret"' in db.get_prompt_by_uuid(uid)["prompt_definition"]


def test_caller_rollback_and_replaced_native_identity_never_advance_receipt(db):
    sync = owner(db)
    sync.select()
    uid = str(uuid4())
    plain = record(keywords=[])
    with db.transaction():
        with pytest.raises(DatabaseError, match="transaction ownership"):
            sync.apply(uid, "one", plain)
    assert sync.acknowledged_head(uid) is None
    assert sync.apply(uid, "one", plain) == "applied"
    # Simulate a detached data repair which retains the UUID but changes the native identity.
    with db.transaction(immediate=True) as conn:
        conn.execute(
            "UPDATE Prompts SET id=id+100,version=version+1,author='Recovered' WHERE uuid=?",
            (uid,),
        )
    with pytest.raises(ReadingBookmarkHold, match="identity"):
        sync.outgoing(uid)
    assert sync.apply(uid, "one", plain, lineage=("one", False)) == "held"
    (held,) = sync.reviews()
    assert held["reason"] == "identity_collision"
    assert db.get_prompt_by_uuid(uid)["author"] == "Recovered"
    assert sync.resolve(uid, "one", held["witness"], "local") == "applied"
    assert sync.outgoing(uid)["record"]["author"] == "Recovered"


@pytest.mark.parametrize("old_version", [4, 5, 6])
def test_populated_prompt_collection_survives_native_and_detached_upgrade(
    tmp_path, monkeypatch, old_version
):
    from tldw_chatbook.Backup_Recovery.sqlite_validation import validate_candidate
    from tldw_chatbook.DB.recovery_core import core_adapters

    original = tmp_path / "original.db"
    restored = tmp_path / "restored.db"
    with monkeypatch.context() as patch:
        patch.setattr(PromptsDatabase, "_CURRENT_SCHEMA_VERSION", old_version)
        previous = PromptsDatabase(original, "old")
        pid, uid, _ = previous.add_prompt(
            "Retained", "", None, user_prompt="old body", keywords=["archive"]
        )
        LocalPromptService(previous).create_prompt_collection(
            {"name": "Before upgrade", "prompt_ids": [pid]}
        )
        previous.close()
    before = original.read_bytes()
    shutil.copyfile(original, restored)
    adapter = next(
        item for item in core_adapters() if item.owner_id == "db.prompts.primary"
    )
    assert adapter.validate(restored) == ()
    assert validate_candidate(adapter, restored, Event(), migrate=True) == ()
    assert original.read_bytes() == before
    for path in (original, restored):
        migrated = PromptsDatabase(path, "current")
        try:
            conn = migrated.get_connection()
            assert conn.execute("SELECT version FROM schema_version").fetchone()[0] == 7
            assert (
                conn.execute(
                    "SELECT prompt_id FROM LocalPromptCollectionItems"
                ).fetchone()[0]
                == pid
            )
            assert migrated.get_prompt_history_count(uid) == 1
            sync = owner(migrated)
            assert not sync.selected()
            sync.select()
            staged = sync.outgoing(uid)
            assert staged["record"]["user_prompt"] == "old body"
            sync.acknowledge(staged, "one")
            assert adapter.validate(path) == ()
        finally:
            migrated.close()


class PromptPages:
    """Replay a complete home inventory through the shared exchange."""

    def __init__(self, items):
        self.items = items
        self.scans = 0

    async def request(self, method, path, *, json):
        assert method == "POST" and path.endswith("/scan")
        self.scans += 1
        start = int(json["after"] or 0)
        end = start + json["limit"]
        return {
            **json,
            "items": self.items[start:end],
            "held": 0,
            "next": str(end) if end < len(self.items) else None,
        }


async def scan_prompts(sync, home):
    from tldw_chatbook.Sync_Interop import prompt_contract
    from tldw_chatbook.Sync_Interop.reading_exchange import exchange

    return await exchange(
        sync,
        home,
        dataset_id="library",
        device_id="desktop",
        owner_epoch=str(uuid4()),
        protocol=prompt_contract,
        check=sync.check,
    )


@pytest.mark.asyncio
async def test_quiet_prompt_replay_checks_enrollment_per_page_and_accounts_for_every_id(
    db,
):
    checks = 0

    def check():
        nonlocal checks
        checks += 1

    sync = PromptSync(db, "personal", "desktop", check)
    sync.select()
    items = [
        dict(id=str(uuid4()), head="one", record=record(name=f"Prompt {i}"))
        for i in range(201)
    ]
    for item in items:
        assert sync.apply(**item) == "applied"
    home = PromptPages(items)
    checks = 0
    result = await scan_prompts(sync, home)
    assert (result.sent, result.received, result.held) == (0, 0, 0)
    assert home.scans == 3
    assert home.scans <= checks <= 16 * home.scans
    assert not sync.reviews()

    # The complete inventory must still detect a lost item and a changed receipt.
    missing = items.pop()
    assert (await scan_prompts(sync, home)).held == 1
    assert sync.reviews()[0]["reason"] == "missing_from_home"
    items.append(missing)
    assert (await scan_prompts(sync, home)).held == 0
    assert not sync.reviews()
    items[-1]["record"]["details"] = "Different body at the same revision"
    with pytest.raises(ValueError, match="different prompts"):
        await scan_prompts(sync, home)


@pytest.mark.asyncio
async def test_prompt_page_rechecks_keywords_changed_while_waiting_for_home(
    db, monkeypatch
):
    sync = owner(db)
    sync.select()
    uid = str(uuid4())
    item = dict(id=uid, head="one", record=record())
    assert sync.apply(**item) == "applied"
    home = PromptPages([item])
    scan = home.request
    conn = db.get_connection()
    before = conn.execute(
        "SELECT version FROM Prompts WHERE uuid=?", (uid,)
    ).fetchone()[0]

    async def edit_during_scan(*args, **kwargs):
        assert not conn.in_transaction
        # Simulate a writer that changes membership without staging a source or
        # incrementing the prompt version. The outgoing page is already closed.
        with db.transaction() as writer:
            writer.execute(
                "DELETE FROM PromptKeywordLinks WHERE prompt_id=(SELECT id FROM Prompts WHERE uuid=?)",
                (uid,),
            )
        assert not sync.unchanged_page([(uid, None, None)])
        return await scan(*args, **kwargs)

    monkeypatch.setattr(home, "request", edit_during_scan)
    assert (await scan_prompts(sync, home)).received == 0
    source = conn.execute(
        "SELECT native_version,record_json FROM prompt_sync_sources WHERE prompt_uuid=?",
        (uid,),
    ).fetchone()
    assert source["native_version"] == before
    assert json.loads(source["record_json"])["keywords"] == []
    staged = sync.outgoing(uid)
    assert staged["expected_head"] == "one" and staged["record"]["keywords"] == []
    assert not sync.unchanged_page([(uid, "one", item["record"])])
    assert sync.outgoing(uid) == staged


def test_prompt_page_rechecks_enrollment_before_returning_clean_ids(db):
    sync = owner(db)
    sync.select()
    uid = str(uuid4())
    assert sync.apply(uid, "first", record()) == "applied"
    checks = 0

    def revoke():
        nonlocal checks
        checks += 1
        if checks == 2:
            raise ValueError("Stopped")

    sync.check = revoke
    with pytest.raises(ValueError, match="Stopped"):
        sync.unchanged_page([(uid, None, None)])
    assert not db.get_connection().in_transaction
    with pytest.raises(ValueError, match="not enrolled"):
        owner(db, selection="other").unchanged_page([(uid, None, None)])
