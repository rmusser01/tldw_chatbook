"""Recover surviving native collections after a home database rollback."""

from uuid import uuid4
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from Tests.Library.test_personal_collections import open_library, sync_owner
from tldw_chatbook.Sync_Interop.personal_collection_contract import new_record


@pytest.fixture
def replica(tmp_path):
    library = open_library(tmp_path / "personal.db")
    sync = sync_owner(library)
    sync.select()
    yield library, sync
    library.db.close()


def test_review_a_prior_home_head_and_republish_even_when_an_old_receipt_matches(
    replica,
):
    library, sync = replica
    first = library.create(new_record("One"))
    uid = first["id"]
    sync.acknowledge(sync.outgoing(uid), "one")
    second = library.replace(uid, 1, {**first["record"], "name": "Two"})
    sync.acknowledge(sync.outgoing(uid), "two")
    assert sync.apply(uid, "one", first["record"]) == "held"
    [review] = sync.reviews()
    assert review["reason"] == "restored_home" and review["local"] == second["record"]
    assert sync.resolve(uid, "one", review["witness"], "local") == "applied"
    pending = sync.outgoing(uid)
    assert pending["expected_head"] == "one"
    sync.acknowledge(pending, "two")
    sync.acknowledge(pending, "two")
    assert sync.outgoing(uid) is None and sync.reviews() == []


def test_a_missing_accepted_collection_needs_review_and_never_discards_the_survivor(
    replica,
):
    library, sync = replica
    item = library.create(new_record("Survivor"))
    uid = item["id"]
    sync.acknowledge(sync.outgoing(uid), "accepted")
    assert sync.review_missing(set()) == {uid}
    [review] = sync.reviews()
    assert review["reason"] == "missing_from_home" and review["record"] is None
    assert sync.resolve(uid, None, review["witness"], "home") == "held"
    assert sync.outgoing(uid) is None
    assert sync.resolve(uid, None, review["witness"], "local") == "applied"
    pending = sync.outgoing(uid)
    assert pending["expected_head"] is None and pending["record"] == item["record"]
    sync.acknowledge(pending, "accepted")
    assert sync.review_missing({uid}) == set() and sync.outgoing(uid) is None
    assert sync.review_missing(set()) == {uid}
    assert sync.apply(uid, "accepted", item["record"]) == "unchanged"
    assert sync.reviews() == []


def test_restored_home_can_lose_an_unadopted_first_link_collision(replica):
    library, sync = replica
    item = library.create(new_record("Independent local collection"))
    uid = item["id"]
    assert (
        sync.apply(uid, "collision", new_record("Independent home collection"))
        == "held"
    )
    assert sync.review_missing(set()) == {uid}
    [review] = sync.reviews()
    assert review["reason"] == "missing_from_home"
    assert sync.resolve(uid, None, review["witness"], "local") == "applied"
    assert sync.outgoing(uid)["record"] == item["record"]


def test_an_unseen_older_native_revision_requires_review_even_with_a_fresh_device(
    replica,
):
    library, sync = replica
    uid = str(uuid4())
    later = new_record("Later")
    latest_head = "3.sha256:" + "a" * 64
    earlier_head = "2.sha256:" + "b" * 64
    assert sync.apply(uid, latest_head, later) == "applied"
    earlier = {**later, "name": "Earlier"}
    assert sync.apply(uid, earlier_head, earlier) == "held"
    [review] = sync.reviews()
    assert review["reason"] == "restored_home"
    assert library.get(uid)["record"] == later
    assert sync.resolve(uid, earlier_head, review["witness"], "home") == "applied"
    assert library.get(uid)["record"] == earlier


def test_unobserved_member_edits_do_not_offer_to_relink_an_explicitly_removed_target(
    replica,
):
    library, sync = replica
    with library.db.transaction() as conn:
        conn.execute(
            "INSERT INTO library_collections VALUES ('old','Desk','','2000-01-01','2000-01-01',NULL)"
        )
        conn.execute(
            "INSERT INTO library_collection_items VALUES ('member','old','note','one','Note','2000-01-01')"
        )
    library.import_legacy(library.preview_legacy()["witness"])
    [item] = library.list_page()["items"]
    uid, record = item["id"], item["record"]
    sync.acknowledge(sync.outgoing(uid), "1.sha256:" + "a" * 64)
    target = {"domain": "notes.note", "object": "one"}
    targets = SimpleNamespace(
        scope=None, check=lambda: None, resolve=lambda *args: target
    )
    library.targets = SimpleNamespace(retain=lambda: nullcontext(targets))
    # One observed home rename preserves untouched member eligibility.
    renamed = {**record, "name": "Desk notes"}
    assert (
        sync.apply(
            uid, "2.sha256:" + "b" * 64, renamed, lineage=("1.sha256:" + "a" * 64, True)
        )
        == "applied"
    )
    assert library.preview_legacy()["collections"][0]["linkable"] == 1
    # A link and unlink occurred between syncs. The final member bytes are identical.
    assert (
        sync.apply(
            uid, "4.sha256:" + "d" * 64, renamed, lineage=("2.sha256:" + "b" * 64, True)
        )
        == "applied"
    )
    assert library.preview_legacy()["collections"][0]["linkable"] == 0


def test_one_newer_revision_on_a_restored_branch_needs_review(replica):
    library, sync = replica
    uid = str(uuid4())
    mine = new_record("Unique notes", "Only copy of my description")
    my_head = "2.sha256:" + "a" * 64
    other = new_record("Revised on a restored server")
    other_head = "3.sha256:" + "c" * 64
    assert sync.apply(uid, my_head, mine) == "applied"
    assert sync.apply(uid, other_head, other, lineage=(my_head, False)) == "held"
    [review] = sync.reviews()
    assert review["local"] == mine and review["record"] == other
    assert library.get(uid)["record"] == mine


@pytest.mark.asyncio
async def test_mismatched_home_history_reply_cannot_authorize_a_native_replacement(
    replica,
):
    from tldw_chatbook.Sync_Interop.personal_collection_contract import ROUTE
    from tldw_chatbook.Sync_Interop.reading_exchange import _apply_personal_collection

    library, sync = replica
    uid = str(uuid4())
    saved = new_record("First version")
    assert sync.apply(uid, "initial", saved) == "applied"
    scope = {
        "dataset_id": "home",
        "device_id": str(uuid4()),
        "owner_epoch": str(uuid4()),
    }
    incoming = {**saved, "name": "Second version"}

    async def request(method, path, *, json):
        assert method == "POST" and path == ROUTE + "/ancestry"
        assert json == {**scope, "id": uid, "head": "next", "ancestor": "initial"}
        return {**json, "ancestor": "a different history", "descends": True}

    with pytest.raises(ValueError, match="history reply"):
        await _apply_personal_collection(
            sync,
            SimpleNamespace(request=request),
            ROUTE,
            scope,
            uid,
            "next",
            incoming,
            lambda: None,
        )
    assert library.get(uid)["record"] == saved
