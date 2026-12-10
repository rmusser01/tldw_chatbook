"""Resolve a previously staged first-link create only after the home proves its refusal."""

import pytest

from Tests.Sync_Interop.test_notes_first_link_remote import History, event
from Tests.Sync_Interop.test_notes_first_link_store import attached, local_phase
from Tests.Sync_Interop.test_notes_publication import publisher, queue
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.Sync_Interop.notes_first_link_remote import (
    NotesFirstLinkRemote,
    NotesRemoteHistoryError,
)
from tldw_chatbook.tldw_api import SyncV2PushResponse
from tldw_chatbook.tldw_api.sync_schemas import SyncV2ConflictRecord


class ConflictHome(History):
    def __init__(self):
        super().__init__()
        self.attempt = None
        self.mode = "conflict"
        self.kind = "encrypted_content_edit"
        self.anchor = "event-7"

    async def push_sync_v2_envelopes(self, request):
        self.attempt = request.envelopes[0]
        if self.mode == "lost_ack":
            raise TimeoutError
        if self.mode == "accept":
            return await super().push_sync_v2_envelopes(request)
        record = dict(
            conflict_id="conflict",
            domain="notes.note",
            object_id="occupied",
            client_envelope_id=self.attempt.client_envelope_id,
            server_cursor=11,
        )
        if self.mode == "foreign_object":
            record["object_id"] = "other"
        return SyncV2PushResponse(dataset_id="ds", conflicts=[record])

    async def list_sync_v2_conflicts(
        self, *, dataset_id, status, domain, device_id, offset, limit
    ):
        assert (dataset_id, status, domain, device_id) == (
            "ds",
            "unresolved",
            "notes.note",
            "a",
        )
        assert 1 <= limit <= 20
        if offset:
            return []
        return [
            SyncV2ConflictRecord(
                conflict_id="conflict",
                dataset_id="ds",
                domain="notes.note",
                entity_id="occupied",
                conflict_type=self.kind,
                local_envelope_id=self.attempt.client_envelope_id,
                server_sequence=11,
                metadata={"conflicting_envelope_id": self.anchor},
            )
        ]


@pytest.fixture
def race(tmp_path):
    db = CharactersRAGDB(tmp_path / "owner.db", client_id="a")
    home = ConflictHome()
    db.add_note("Same title", "original local", note_id="occupied")
    writer, store = attached(db, home)
    store.start("enrollment")
    db.update_note("occupied", {"content": "second local"}, expected_version=1)
    assert store.scan_local_page(local_phase(store), limit=10).phase == "publish"
    home.events = [event(7, "occupied", body="other source")]
    try:
        yield db, home, writer, NotesFirstLinkRemote(writer, check_scope=lambda: None)
    finally:
        db.close_connection()


@pytest.mark.asyncio
async def test_rejected_create_rekeys_original_versions_and_retains_later_edits(race):
    db, home, writer, remote = race
    assert await writer.push_next() == "blocked" and remote.has_rejected_create()
    before = [
        (i["client_sequence"], i["local_version"], i["payload_json"]) for i in queue(db)
    ]
    assert (
        await remote.apply_page(cursor=0, frontier=7)
    ).reason == "note_identity_collision"
    preview = await remote.review_collision(object_id="occupied", frontier=7)
    assert (
        preview["local"]["content"] == "second local"
        and preview["remote"]["content"] == "other source"
    )
    db.update_note("occupied", {"content": "during review"}, expected_version=2)
    args = dict(
        object_id="occupied",
        frontier=7,
        choice="keep_both",
        review_id=preview["review_id"],
    )
    with pytest.raises(ValueError):
        await remote.confirm_collision(**args)
    args["review_id"] = (
        await remote.review_collision(object_id="occupied", frontier=7)
    )["review_id"]
    decision = await remote.confirm_collision(**args)
    assert await remote.confirm_collision(**args) == decision
    assert (
        len({decision["incoming_local_id"], decision["local_object_id"], "occupied"})
        == 3
    )
    assert db.get_note_by_id(decision["incoming_local_id"])["content"] == "other source"
    assert db.get_note_by_id("occupied")["content"] == "during review"
    after = queue(db)
    assert [i["local_version"] for i in after] == [1, 2]
    assert [i["payload_json"] for i in after] == [x[2] for x in before]
    assert all(
        i["client_sequence"] > before[-1][0]
        and i["request_json"] is None
        and not i["blocked_reason"]
        for i in after
    )
    assert (
        db.get_connection()
        .execute(
            "SELECT json_extract(payload_json,'$.content') FROM note_sync_first_link_changes WHERE local_version=3"
        )
        .fetchone()[0]
        == "during review"
    )
    assert not remote.has_rejected_create()


@pytest.mark.asyncio
async def test_explicit_adoption_retires_refused_intents_when_current_rows_match(race):
    db, home, writer, remote = race
    assert await writer.push_next() == "blocked"
    home.events = [event(7, "occupied", body="second local")]
    found = await remote.review_collision(object_id="occupied", frontier=7)
    assert "adopt" in found["choices"]
    args = dict(
        object_id="occupied", frontier=7, choice="adopt", review_id=found["review_id"]
    )
    assert await remote.confirm_collision(**args) == await remote.confirm_collision(
        **args
    )
    assert not queue(db)
    assert (await remote.apply_page(cursor=0, frontier=7)).status == "complete"
    assert db.get_note_by_id("occupied")["content"] == "second local"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "broken", ["lost_ack", "foreign_object", "attempted_successor", "tampered_request"]
)
async def test_uncertain_or_foreign_create_cannot_be_reassigned(race, broken):
    db, home, writer, remote = race
    home.mode = broken
    if broken == "lost_ack":
        with pytest.raises(TimeoutError):
            await writer.push_next()
    else:
        assert await writer.push_next() == "blocked"
    if broken == "attempted_successor":
        db.get_connection().execute(
            "UPDATE note_sync_publish_intents SET request_json='{}' WHERE operation='edit'"
        )
    elif broken == "tampered_request":
        db.get_connection().execute(
            "UPDATE note_sync_publish_intents SET request_json='{}' WHERE operation='create'"
        )
    assert not remote.has_rejected_create()
    assert (
        await remote.apply_page(cursor=0, frontier=7)
    ).reason == "note_reserved_for_publication"
    assert len(queue(db)) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "broken", ["accepted_attempt", "foreign_anchor", "wrong_conflict"]
)
async def test_decision_requires_the_scoped_server_refusal_and_distinct_accepted_history(
    race, broken
):
    db, home, writer, remote = race
    assert await writer.push_next() == "blocked"
    if broken == "accepted_attempt":
        home.events[0].client_envelope_id = home.attempt.client_envelope_id
    elif broken == "foreign_anchor":
        home.anchor = "absent"
    else:
        home.kind = "note_projection_conflict"
    with pytest.raises(
        NotesRemoteHistoryError, match="note_create_refusal_unconfirmed"
    ):
        await remote.review_collision(object_id="occupied", frontier=7)
    assert db.get_note_by_id("occupied")["content"] == "second local"
    assert len(queue(db)) == 2
    assert (
        not db.get_connection()
        .execute("SELECT 1 FROM note_sync_collision_reviews")
        .fetchone()
    )


@pytest.mark.asyncio
async def test_split_cannot_redirect_an_authored_link_in_an_earlier_unsent_revision(
    tmp_path,
):
    db = CharactersRAGDB(tmp_path / "links.db", client_id="a")
    try:
        home = ConflictHome()
        db.add_note("Same title", "[first](note://other)", note_id="occupied")
        writer, store = attached(db, home)
        store.start("enrollment")
        db.update_note(
            "occupied", {"content": "[self](note://occupied)"}, expected_version=1
        )
        db.update_note("occupied", {"content": "latest plain text"}, expected_version=2)
        store.scan_local_page(local_phase(store), limit=10)
        home.events = [event(7, "occupied", body="other")]
        assert await writer.push_next() == "blocked"
        remote = NotesFirstLinkRemote(writer, check_scope=lambda: None)
        with pytest.raises(
            NotesRemoteHistoryError, match="note_collision_review_unavailable"
        ):
            await remote.review_collision(object_id="occupied", frontier=7)
        assert len(queue(db)) == 3
        assert db.get_note_by_id("occupied")["content"] == "latest plain text"
    finally:
        db.close_connection()


@pytest.mark.asyncio
async def test_definitive_refusal_found_beyond_the_first_conflict_page(race):
    _, home, writer, remote = race
    assert await writer.push_next() == "blocked"
    original = home.list_sync_v2_conflicts

    async def paged(**filters):
        [target] = await original(**(filters | {"offset": 0}))
        if filters["offset"] == 0:
            return [
                target.model_copy(update={"local_envelope_id": f"unrelated-{i}"})
                for i in range(20)
            ]
        return [target]

    home.list_sync_v2_conflicts = paged
    with pytest.raises(NotesRemoteHistoryError):
        await remote.review_collision(object_id="occupied", frontier=7, max_pages=1)
    assert (
        await remote.review_collision(object_id="occupied", frontier=7, max_pages=2)
    )["choices"] == ("keep_both",)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prior", ["unsent", "refused", "lost_ack", "accepted_after_loss", "tampered_echo"]
)
async def test_upgraded_v93_reservation_preserves_custody_during_the_initial_remote_scan(
    tmp_path, monkeypatch, prior
):
    path = tmp_path / "existing.sqlite"
    home = ConflictHome()
    with monkeypatch.context() as historical:
        historical.setattr(CharactersRAGDB, "_CURRENT_SCHEMA_VERSION", 93)
        db = CharactersRAGDB(path, client_id="a")
        try:
            writer = publisher(db, home)
            writer.attach_writer(last_server_sequence=0)
            db.add_note("Local", "old baseline", note_id="occupied")
            db.update_note("occupied", {"content": "old edit"}, expected_version=1)
            if prior == "refused":
                assert await writer.push_next() == "blocked"
            if prior in {"lost_ack", "accepted_after_loss", "tampered_echo"}:
                home.mode = "lost_ack"
                with pytest.raises(TimeoutError):
                    await writer.push_next()
        finally:
            db.close_connection()
    home.events = [event(7, "occupied", body="foreign")]
    if prior in {"accepted_after_loss", "tampered_echo"}:
        echo = home.attempt.model_copy(
            update={"server_cursor": 7, "apply_status": "applied", "status": "accepted"}
        )
        if prior == "tampered_echo":
            echo = echo.model_copy(
                update={
                    "payload": home.events[0].payload,
                    "payload_hash": home.events[0].payload_hash,
                }
            )
        home.events = [echo]
    db = CharactersRAGDB(path, client_id="a")
    try:
        writer, store = attached(db, home)
        run = store.bind_server_owner(store.start("now"), "alice")
        store.checkpoint(run, phase="remote", frontier=7)
        remote = NotesFirstLinkRemote(writer, check_scope=lambda: None)
        held = await remote.apply_page(cursor=0, frontier=7)
        if prior == "accepted_after_loss":
            assert held.status == "complete"
            assert db.get_note_by_id("occupied")["content"] == "old edit"
            assert [r["local_version"] for r in queue(db)] == [2]
            assert (
                db.get_connection()
                .execute("SELECT synced_local_version FROM note_sync_replica_heads")
                .fetchone()[0]
                == 1
            )
            assert (await remote.apply_page(cursor=0, frontier=7)).status == "complete"
            return
        if prior in {"lost_ack", "tampered_echo"}:
            assert held.reason == "note_reserved_for_publication"
            assert queue(db)[0]["request_json"] is not None
            return
        assert held.reason == "note_identity_collision"
        review = await remote.review_collision(object_id="occupied", frontier=7)
        result = await remote.confirm_collision(
            object_id="occupied",
            frontier=7,
            review_id=review["review_id"],
            choice="keep_both",
        )
        assert db.get_note_by_id("occupied")["content"] == "old edit"
        assert db.get_note_by_id(result["incoming_local_id"])["content"] == "foreign"
        assert [r["local_version"] for r in queue(db)] == [1, 2]
        assert all(
            r["request_json"] is None and r["client_sequence"] > 2 for r in queue(db)
        )
    finally:
        db.close_connection()
