"""Bounded first-link history against the real file-backed Notes owner."""

from __future__ import annotations

import pytest

from Tests.Sync_Interop.test_notes_publication import Transport, publisher
from Tests.Sync_Interop.test_notes_replica_repository import (
    envelope,
    recorded_source_head,
)
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.tldw_api import SyncV2PullResponse
from tldw_chatbook.tldw_api.exceptions import APIResponseError
from tldw_chatbook.tldw_api.sync_schemas import SyncV2NotesFirstLinkInventoryPage


def event(cursor, note_id, *, previous=None, body="remote", device="peer", trash=False):
    return envelope(
        1 if previous is None else previous.object_revision + 1,
        object_id=note_id,
        server_cursor=cursor,
        client_envelope_id=f"event-{cursor}",
        device_id=device,
        status="accepted",
        tombstone=trash,
        value={} if trash else {"title": "Same title", "content": body},
        previous=previous,
    )


class History(Transport):
    """The companion's filtered, sparse, explicitly-cursored Notes stream."""

    def __init__(self):
        super().__init__()
        self.events = []
        self.pulls = []
        self.inventory_reads = 0
        self.reply = None
        self.after_pull = None
        self.product_change = {}

    async def get_server_note(self, note_id):
        tip = next(e for e in reversed(self.events) if e.object_id == note_id)
        if self.product_change is None:
            raise APIResponseError(404, "synthetic private body")
        return {
            "id": note_id,
            "version": tip.object_revision,
            "deleted": tip.deleted,
            "client_id": "alice",
            **tip.payload,
            **self.product_change,
        }

    async def pull_sync_v2_envelopes(
        self, *, dataset_id, device_id, cursor, domains, page_size, include_own_changes
    ):
        assert (dataset_id, device_id, domains) == ("ds", "a", ["notes.note"])
        self.pulls.append(cursor)
        if self.after_pull:
            self.after_pull()
        if self.reply is not None:
            return self.reply
        visible = [
            e
            for e in self.events
            if e.server_cursor > int(cursor)
            and (include_own_changes or e.device_id != device_id)
        ]
        page = visible[:page_size]
        return SyncV2PullResponse(
            dataset_id=dataset_id,
            envelopes=page,
            next_cursor=str(page[-1].server_cursor) if page else cursor,
            has_more=len(visible) > page_size,
        )

    async def get_sync_v2_notes_first_link_inventory(
        self, *, dataset_id, device_id, offset, limit
    ):
        assert (dataset_id, device_id, offset, limit) == ("ds", "a", 0, 1)
        self.inventory_reads += 1
        return SyncV2NotesFirstLinkInventoryPage(
            dataset_id=dataset_id,
            device_id=device_id,
            through_server_cursor=max(
                (e.server_cursor for e in self.events), default=0
            ),
            counts={
                "projected": 0,
                "untracked": 0,
                "divergent": 0,
                "held": 0,
                "trashed": 0,
            },
            next_offset=None,
            scan_complete=True,
        )


@pytest.fixture
def source(tmp_path):
    handle = CharactersRAGDB(tmp_path / "library.db", client_id="a")
    try:
        yield handle, History()
    finally:
        handle.close_connection()


def reader(source, *, check=lambda: None):
    from tldw_chatbook.Sync_Interop.notes_first_link_remote import NotesFirstLinkRemote

    db, transport = source
    pub = publisher(db, transport)
    pub.attach_writer(last_server_sequence=0)
    return NotesFirstLinkRemote(pub, check_scope=check)


@pytest.mark.asyncio
async def test_sparse_own_echo_and_lost_checkpoint_replay_stop_at_fixed_frontier(
    source,
):
    db, transport = source
    own = event(3, "one", device="a")
    other = event(8, "two")
    later = event(17, "one", previous=own, body="after the snapshot")
    transport.events = [own, other, later]
    remote = reader(source)
    first = await remote.apply_page(cursor=0, frontier=8, limit=1)
    assert (first.status, first.cursor) == ("progress", 3)
    db.close_connection()
    remote = reader(source)
    replay = await remote.apply_page(cursor=0, frontier=8, limit=1)
    assert (replay.status, replay.cursor) == ("progress", 3)
    done = await remote.apply_page(cursor=3, frontier=8, limit=10)
    assert (done.status, done.cursor) == ("complete", 8)
    assert transport.pulls == ["0", "0", "3"]
    assert db.get_note_by_id("one")["version"] == 1
    assert db.get_note_by_id("one")["content"] == "remote"
    assert db.get_note_by_id("one")["title"] == db.get_note_by_id("two")["title"]
    assert (
        db.get_connection()
        .execute("SELECT count(*) FROM note_sync_replica_receipts")
        .fetchone()[0]
        == 2
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "damage",
    [
        "scope",
        "domain",
        "order",
        "next",
        "from",
        "size",
        "origin",
        "alias",
        "duplicate",
    ],
)
async def test_untrusted_page_cannot_commit_its_plausible_prefix(source, damage):
    db, transport = source
    one, two = event(2, "one"), event(6, "two")
    reply = SyncV2PullResponse(dataset_id="ds", envelopes=[one, two], next_cursor="6")
    if damage == "scope":
        reply.dataset_id = "foreign"
    elif damage == "domain":
        two.domain = "chat.message"
    elif damage == "order":
        two.server_cursor = 2
    elif damage == "next":
        reply.next_cursor = "4"
    elif damage == "from":
        reply.from_cursor = 1
    elif damage == "origin":
        two.device_id = "server-origin"
        two.routing_metadata = {
            "origin": "server",
            "server_device_id": "server-origin",
            "server_owner_user_id": "bob",
        }
    elif damage == "alias":
        two.server_sequence = 9
    elif damage == "duplicate":
        two.client_envelope_id = one.client_envelope_id
    transport.reply = reply
    result = await reader(source).apply_page(
        cursor=0, frontier=6, limit=1 if damage == "size" else 2
    )
    assert (result.status, result.cursor, result.reason) == (
        "held",
        0,
        "invalid_notes_history_page",
    )
    assert db.get_note_by_id("one") is None
    assert db.get_note_by_id("two") is None


@pytest.mark.asyncio
async def test_short_server_history_holds_at_last_safe_receipt(source):
    db, transport = source
    transport.events = [event(3, "delivered")]
    remote = reader(source)
    result = await remote.apply_page(cursor=0, frontier=11)
    assert (result.status, result.cursor, result.reason) == (
        "held",
        3,
        "notes_history_blocked",
    )
    assert db.get_note_by_id("delivered")["version"] == 1
    retry = await remote.apply_page(cursor=result.cursor, frontier=11)
    assert (retry.status, retry.cursor, retry.reason) == (
        "held",
        3,
        "notes_history_blocked",
    )


@pytest.mark.asyncio
async def test_device_or_storage_change_after_pull_denies_all_product_writes(source):
    db, transport = source
    transport.events = [event(3, "private")]
    active = [True]

    def require_current_source():
        if not active[0]:
            raise PermissionError("source changed")

    remote = reader(source, check=require_current_source)
    transport.after_pull = lambda: active.__setitem__(0, False)
    with pytest.raises(PermissionError):
        await remote.apply_page(cursor=0, frontier=3)
    assert db.get_note_by_id("private") is None


@pytest.mark.asyncio
async def test_dirty_delete_stops_before_later_unrelated_rows(source):
    db, transport = source
    first = event(3, "owned")
    transport.events = [first]
    remote = reader(source)
    assert (await remote.apply_page(cursor=0, frontier=3)).status == "complete"
    db.update_note("owned", {"content": "local edit"}, expected_version=1)
    transport.events += [
        event(7, "owned", previous=first, trash=True),
        event(11, "later"),
    ]
    result = await remote.apply_page(cursor=3, frontier=11)
    assert (result.status, result.cursor, result.reason, result.object_id) == (
        "held",
        3,
        "note_local_edit",
        "owned",
    )
    assert db.get_note_by_id("owned")["content"] == "local edit"
    assert db.get_note_by_id("later") is None
    assert (
        db.get_connection()
        .execute("SELECT count(*) FROM note_sync_publish_intents")
        .fetchone()[0]
        == 1
    )


@pytest.mark.asyncio
async def test_review_replays_all_object_pages_and_the_decision_survives_lost_reply(
    source,
):
    db, transport = source
    db.add_note("Same title", "local", note_id="occupied")
    start = event(4, "occupied")
    tip = event(13, "occupied", previous=start, body="latest")
    transport.events = [start, event(10, "between"), tip]
    remote = reader(source)
    held = await remote.apply_page(cursor=0, frontier=13)
    assert (held.status, held.reason, held.object_id, held.cursor) == (
        "held",
        "note_identity_collision",
        "occupied",
        0,
    )
    preview = await remote.review_collision(object_id="occupied", frontier=13, limit=1)
    assert preview["local"]["content"] == "local"
    assert preview["remote"]["content"] == "latest"
    assert preview["choices"] == ("keep_both",)
    assert db.get_note_by_id("between") is None
    assert (
        db.get_connection()
        .execute("SELECT count(*) FROM note_sync_replica_receipts")
        .fetchone()[0]
        == 0
    )
    # An unrelated later edit requires a fresh check, but the reviewed object still has this exact tip.
    transport.events.append(event(19, "other"))
    remote = reader(source)
    args = dict(
        object_id="occupied",
        frontier=13,
        review_id=preview["review_id"],
        choice="keep_both",
        limit=1,
    )
    decision = await remote.confirm_collision(**args)
    assert (await remote.confirm_collision(**args)) == decision
    assert db.get_note_by_id(decision["incoming_local_id"])["content"] == "latest"
    assert db.get_note_by_id("occupied")["content"] == "local"
    assert db.get_note_by_id("other") is None
    done = await remote.apply_page(cursor=0, frontier=13)
    assert (done.status, done.cursor) == ("complete", 13)
    assert db.get_note_by_id("between")["version"] == 1
    assert (
        db.get_connection()
        .execute("SELECT count(*) FROM note_sync_publish_intents")
        .fetchone()[0]
        == 1
    )


@pytest.mark.asyncio
async def test_confirmation_refuses_an_object_edited_since_review(source):
    from tldw_chatbook.Sync_Interop.notes_first_link_remote import (
        NotesRemoteReviewStale,
    )

    db, transport = source
    db.add_note("Same title", "same", note_id="occupied")
    start = event(3, "occupied", body="same")
    transport.events = [start]
    remote = reader(source)
    preview = await remote.review_collision(object_id="occupied", frontier=3)
    assert preview["choices"] == ("adopt", "keep_both")
    transport.events.append(event(9, "occupied", previous=start, body="new"))
    with pytest.raises(NotesRemoteReviewStale, match="remote_note_head_changed"):
        await remote.confirm_collision(
            object_id="occupied",
            frontier=3,
            review_id=preview["review_id"],
            choice="adopt",
        )
    assert db.get_note_by_id("occupied")["content"] == "same"
    assert (
        db.get_connection()
        .execute("SELECT count(*) FROM note_sync_replica_receipts")
        .fetchone()[0]
        == 0
    )
    changed = await remote.review_collision(object_id="occupied", frontier=9)
    assert (
        changed["review_id"] != preview["review_id"]
        and changed["remote"]["content"] == "new"
    )


@pytest.mark.asyncio
async def test_review_budget_cannot_authorize_a_partial_history(source):
    from tldw_chatbook.Sync_Interop.notes_first_link_remote import (
        NotesRemoteHistoryError,
    )

    db, transport = source
    db.add_note("Same title", "local", note_id="occupied")
    start = event(3, "occupied")
    transport.events = [
        start,
        event(7, "unrelated"),
        event(20, "occupied", previous=start),
    ]
    with pytest.raises(NotesRemoteHistoryError, match="notes_history_page_limit"):
        await reader(source).review_collision(
            object_id="occupied", frontier=20, limit=1, max_pages=2
        )
    assert (
        db.get_connection()
        .execute("SELECT count(*) FROM note_sync_collision_reviews")
        .fetchone()[0]
        == 0
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "physical_change",
    [
        None,
        {"version": 3},
        {"message_id": "unexpected"},
        {"content": "unrecorded"},
        {"deleted": True},
    ],
)
async def test_unchanged_transport_tip_cannot_adopt_an_absent_or_divergent_product(
    source, physical_change
):
    from tldw_chatbook.Sync_Interop.notes_first_link_remote import (
        NotesRemoteHistoryError,
    )

    db, transport = source
    db.add_note("Same title", "same", note_id="occupied")
    transport.events = [event(3, "occupied", body="same")]
    remote = reader(source)
    preview = await remote.review_collision(object_id="occupied", frontier=3)
    transport.product_change = physical_change
    with pytest.raises(
        NotesRemoteHistoryError, match="remote_note_product_unavailable"
    ):
        await remote.confirm_collision(
            object_id="occupied",
            frontier=3,
            review_id=preview["review_id"],
            choice="adopt",
        )
    assert (
        db.get_connection()
        .execute("SELECT count(*) FROM note_sync_replica_receipts")
        .fetchone()[0]
        == 0
    )


@pytest.mark.asyncio
async def test_authenticated_home_user_proves_origin_without_changing_local_receipt_principal(
    source,
):
    from tldw_chatbook.Sync_Interop.notes_first_link_remote import NotesFirstLinkRemote

    db, transport = source
    db.add_note("Same title", "local", note_id="occupied")
    writer = publisher(db, transport)
    writer.attach_writer(last_server_sequence=0)
    remote = NotesFirstLinkRemote(
        writer, check_scope=lambda: None, server_owner_user_id="101"
    )
    first = recorded_source_head(
        routing={"server_owner_user_id": "101"}, status="accepted"
    )
    counterfeit = recorded_source_head(
        5,
        object_id="occupied",
        status="accepted",
        routing={"server_owner_user_id": "alice"},
    )
    transport.events = [first, counterfeit]
    held = await remote.apply_page(cursor=0, frontier=12, limit=1)
    assert held.status == "complete" and db.get_note_by_id("note-1")
    wrong = await remote.apply_page(cursor=12, frontier=15)
    assert wrong.status == "held" and wrong.reason == "invalid_notes_history_page"
    counterfeit.routing_metadata["server_owner_user_id"] = "101"
    review = await remote.review_collision(object_id="occupied", frontier=15)
    await remote.confirm_collision(
        object_id="occupied",
        frontier=15,
        review_id=review["review_id"],
        choice="keep_both",
    )
    owners = db.get_connection().execute(
        "SELECT DISTINCT authenticated_principal_id FROM note_sync_replica_receipts"
    )
    assert [r[0] for r in owners] == ["alice"]
    assert writer.replica.scope == ("home", "alice", "ds")


@pytest.mark.asyncio
async def test_storage_refusal_at_commit_rolls_back_the_product_and_its_receipt(source):
    db, transport = source
    transport.events = [event(4, "incoming")]

    def check():
        connection = db.get_connection()
        if (
            connection.in_transaction
            and connection.execute(
                "SELECT 1 FROM note_sync_replica_receipts"
            ).fetchone()
        ):
            raise PermissionError("device revoked before commit")

    with pytest.raises(PermissionError, match="revoked"):
        await reader(source, check=check).apply_page(cursor=0, frontier=4)
    assert db.get_note_by_id("incoming") is None
    assert (
        not db.get_connection()
        .execute("SELECT 1 FROM note_sync_replica_receipts")
        .fetchone()
    )


@pytest.mark.asyncio
async def test_explicit_keep_both_commits_the_latest_deferred_local_change_once(source):
    from tldw_chatbook.Notes.notes_first_link_store import NotesFirstLinkStore

    db, transport = source
    db.add_note("Same title", "before link", note_id="occupied")
    remote = reader(source)
    NotesFirstLinkStore(remote.writer).start("enrollment-1")
    db.update_note("occupied", {"content": "during link"}, expected_version=1)
    transport.events = [event(3, "occupied")]
    preview = await remote.review_collision(object_id="occupied", frontier=3)
    assert preview["local"]["content"] == "during link"
    connection = db.get_connection()
    assert (
        connection.execute(
            "SELECT count(*) FROM note_sync_first_link_changes"
        ).fetchone()[0]
        == 2
    )
    await remote.confirm_collision(
        object_id="occupied",
        frontier=3,
        review_id=preview["review_id"],
        choice="keep_both",
    )
    assert not connection.execute(
        "SELECT 1 FROM note_sync_first_link_changes"
    ).fetchone()
    assert [
        row[0]
        for row in connection.execute(
            "SELECT json_extract(payload_json,'$.content') FROM note_sync_publish_intents"
        )
    ] == ["during link"]


@pytest.mark.asyncio
async def test_reopened_owner_cannot_resurrect_a_note_purged_during_first_link(source):
    from tldw_chatbook.Notes.notes_first_link_store import NotesFirstLinkStore
    from Tests.Sync_Interop.test_notes_replica_repository import replica

    db, transport = source
    remote = reader(source)
    NotesFirstLinkStore(remote.writer).start("enrollment-1")
    incoming = event(5, "purged")
    transport.events = [incoming]
    assert (await remote.apply_page(cursor=0, frontier=5)).status == "complete"
    db.soft_delete_note("purged", expected_version=1)
    db.hard_delete_note("purged", expected_version=2)
    standalone = CharactersRAGDB(db.db_path_str, client_id="ordinary")
    try:
        assert (
            replica(standalone).apply_note_envelope(incoming)["conflict_type"]
            == "note_first_link_purged"
        )
        assert standalone.get_note_by_id("purged") is None
    finally:
        standalone.close_connection()


@pytest.mark.asyncio
@pytest.mark.parametrize("generated", [("erased", "new-wire"), ("new-local", "erased")])
async def test_keep_both_cannot_reuse_a_purged_identity_for_either_copy(
    source, monkeypatch, generated
):
    from tldw_chatbook.Notes import notes_collision_review
    from tldw_chatbook.Notes.notes_first_link_store import NotesFirstLinkStore

    db, transport = source
    db.add_note("Same title", "private", note_id="occupied")
    remote = reader(source)
    NotesFirstLinkStore(remote.writer).start("enrollment")
    db.add_note("Obsolete", "gone", note_id="erased")
    db.soft_delete_note("erased", expected_version=1)
    db.hard_delete_note("erased", expected_version=2)
    transport.events = [event(3, "occupied")]
    review = await remote.review_collision(object_id="occupied", frontier=3)
    monkeypatch.setattr(notes_collision_review, "uuid4", iter(generated).__next__)
    with pytest.raises(ValueError, match="already in use"):
        await remote.confirm_collision(
            object_id="occupied",
            frontier=3,
            review_id=review["review_id"],
            choice="keep_both",
        )
    assert db.get_note_by_id("erased") is None
    assert (
        not db.get_connection()
        .execute("SELECT 1 FROM note_sync_publish_intents")
        .fetchone()
    )


@pytest.mark.asyncio
async def test_unrelated_local_trash_keeps_its_content_and_reports_a_lifecycle_hold(
    source,
):
    db, transport = source
    db.add_note("Local trash", "hold me", note_id="occupied")
    db.soft_delete_note("occupied", expected_version=1)
    transport.events = [event(6, "occupied")]
    held = await reader(source).apply_page(cursor=0, frontier=6)
    assert (held.cursor, held.reason) == (0, "note_local_trash_collision")
    assert db.get_note_by_id("occupied") is None
    db.restore_note("occupied", expected_version=2)
    assert db.get_note_by_id("occupied")["content"] == "hold me"


@pytest.mark.asyncio
async def test_reader_honors_the_writer_authority_gate_before_network_or_local_application(
    source,
):
    db, transport = source
    remote = reader(source)
    remote.writer.publication_allowed = lambda: False
    transport.events = [event(5, "hidden")]
    with pytest.raises(PermissionError):
        await remote.apply_page(cursor=0, frontier=5)
    assert not transport.pulls and db.get_note_by_id("hidden") is None


@pytest.mark.asyncio
async def test_explicit_review_does_not_disclose_an_untrusted_transport_error(source):
    from tldw_chatbook.Sync_Interop.notes_first_link_remote import (
        NotesRemoteHistoryError,
    )

    db, transport = source
    db.add_note("Same title", "body", note_id="occupied")
    transport.events = [event(3, "occupied")]

    async def reject(_id):
        raise APIResponseError(403, "private server diagnostic")

    transport.get_server_note = reject
    with pytest.raises(NotesRemoteHistoryError, match="^notes_history_unavailable$"):
        await reader(source).review_collision(object_id="occupied", frontier=3)
