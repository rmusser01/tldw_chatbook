"""First-link observations use only the enrolled source and Notes owner."""

from contextlib import contextmanager

import pytest

from Tests.Sync_Interop.test_notes_replica_repository import envelope, replica
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.Sync_Interop.server_sync_service import ServerSyncService
from tldw_chatbook.tldw_api import TLDWAPIClient
from tldw_chatbook.tldw_api.exceptions import APIResponseError


def page(*, through=0, after=None, **counts):
    return {
        "dataset_id": "ds",
        "device_id": "device",
        "through_server_cursor": through,
        "counts": dict.fromkeys(
            ("untracked", "divergent", "projected", "held", "trashed"), 0
        )
        | counts,
        "next_offset": after,
        "scan_complete": after is None,
    }


class MetadataClient(TLDWAPIClient):
    def __init__(self, pages):
        self.pages = iter(pages)
        self.calls = []
        self.after = None

    async def _request(self, method, endpoint, *, params):
        self.calls.append((method, endpoint, params))
        value = next(self.pages)
        if self.after:
            self.after()
        if isinstance(value, Exception):
            raise value
        return value


class Enrollment:
    def __init__(self):
        self.profile = dict(
            source_authority="server",
            server_profile_id="home",
            authenticated_principal_id="alice",
            workspace_scope=None,
            device_id="device",
            dataset_id="ds",
            profile_mode="local_first_sync",
            dry_run_metadata={
                "encryption_policy": "server_trusted_v1",
                "domains": ["notes.note"],
            },
            updated_at="initial",
        )

    def get_sync_v2_profile_state(self, **scope):
        return self.profile


class Sources:
    def __init__(self, *pages):
        self.enrollment = Enrollment()
        self.client = MetadataClient(pages)
        self.current = ("home", "alice")

    @contextmanager
    def sync_client_for_principal(self, server, principal):
        if self.current != (server, principal):
            raise ValueError("changed source and sensitive details")
        yield self.client
        if self.current != (server, principal):
            raise ValueError("changed source and sensitive details")


@pytest.fixture
def owner(tmp_path):
    db = CharactersRAGDB(tmp_path / "source.db", client_id="original")
    yield replica(db)
    db.close_connection()


async def assess(sources, owner, **kwargs):
    service = ServerSyncService(
        None, client_provider=sources, state_repository=sources.enrollment
    )
    return await service.assess_notes_first_link_inventory(
        notes_replica_repository=owner, device_id="device", **kwargs
    )


@pytest.mark.asyncio
async def test_scoped_metadata_only_pages_and_review_counts(owner):
    s = Sources(
        page(through=6, after=2, projected=2, trashed=1),
        page(through=6, untracked=1, held=1),
    )
    result = await assess(s, owner, limit=2)
    assert result.status == "review_required"
    assert result.counts.model_dump() == dict(
        projected=2, untracked=1, divergent=0, held=1, trashed=1
    )
    assert s.client.calls == [
        (
            "GET",
            "/api/v1/sync/notes/first-link-inventory",
            dict(
                dataset_id="ds",
                device_id="device",
                limit=2,
                offset=n,
                include_retired_cursor=True,
            ),
        )
        for n in (0, 2)
    ]
    assert (
        owner.db.get_connection()
        .execute("SELECT count(*) FROM note_sync_replica_receipts")
        .fetchone()[0]
        == 0
    )


@pytest.mark.asyncio
async def test_caught_up_observation_is_not_promotion_and_uses_only_notes_owner(owner):
    assert owner.apply_note_envelope(envelope())["status"] == "applied"
    other = replica(owner.db, principal="bob")
    assert (
        other.apply_note_envelope(
            envelope(object_id="other", entity_id="other", server_cursor=100)
        )["status"]
        == "applied"
    )
    observation = await assess(Sources(page(through=3, projected=1)), owner)
    assert observation.status == "observed"
    assert observation.through_server_cursor == observation.local_receipt_cursor == 3
    assert (
        await assess(Sources(page(through=5, projected=1)), owner)
    ).status == "history_required"
    assert (
        await assess(Sources(page(through=2, projected=1)), owner)
    ).reason == "frontier_regressed"
    assert (await assess(Sources(page(through=3)), owner)).status == "review_required"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "pages,reason",
    [
        ([page(after=2, projected=1)], "invalid_inventory"),
        ([page(after=1, projected=1), page(after=1, projected=1)], "invalid_inventory"),
        (
            [page(through=2, after=1, projected=1), page(through=3, projected=1)],
            "frontier_changed",
        ),
        ([page(trashed=1)], "invalid_inventory"),
        ([page() | {"dataset_id": "foreign"}], "inventory_scope_mismatch"),
        ([page() | {"device_id": "other"}], "inventory_scope_mismatch"),
        ([page() | {"title": "private"}], "invalid_inventory"),
        ([page(through=True)], "invalid_inventory"),
        ([page() | {"scan_complete": False}], "invalid_inventory"),
        ([page(after=1, projected=1), page(after=2, projected=1)], "page_limit"),
        ([APIResponseError(404, "private server detail")], "inventory_unavailable"),
    ],
)
async def test_malformed_incompatible_unstable_or_incomplete_scan_returns_no_counts(
    owner, pages, reason
):
    result = await assess(Sources(*pages), owner, limit=1, max_pages=2)
    assert result.reason == reason
    assert result.counts is None
    assert "private" not in repr(result)


@pytest.mark.asyncio
async def test_source_recheck_discards_entire_scan_without_requesting_second_page(
    owner,
):
    s = Sources(page(after=1, projected=1), page())
    s.client.after = lambda: setattr(s, "current", ("home", "bob"))
    result = await assess(s, owner, limit=1)
    assert result.reason == "source_unavailable"
    assert len(s.client.calls) == 1 and result.counts is None


@pytest.mark.asyncio
async def test_an_older_server_frontier_cannot_supersede_last_scoped_observation(owner):
    old = await assess(Sources(page(through=8, projected=2)), owner)
    result = await assess(Sources(page(through=7, projected=2)), owner, previous=old)
    assert result.reason == "frontier_regressed"


@pytest.mark.asyncio
async def test_revoked_or_other_local_enrollment_refuses_even_an_authorized_server(
    owner,
):
    s = Sources(page())
    s.enrollment.profile["device_id"] = "other"
    result = await assess(s, owner)
    assert result.reason == "enrollment_unavailable"
    assert not s.client.calls


@pytest.mark.asyncio
async def test_changed_local_enrollment_discards_returned_page_and_stops(owner):
    s = Sources(page(after=1, projected=1), page())
    s.client.after = lambda: s.enrollment.profile.update(updated_at="changed")
    result = await assess(s, owner, limit=1)
    assert result.reason == "enrollment_changed" and result.counts is None
    assert len(s.client.calls) == 1


@pytest.mark.asyncio
async def test_local_owner_edit_during_request_discards_scan(owner):
    assert owner.apply_note_envelope(envelope())["status"] == "applied"
    s = Sources(page(through=3, projected=1))
    s.client.after = lambda: owner.db.update_note(
        "note-1", {"content": "concurrent edit"}, expected_version=1
    )
    result = await assess(s, owner)
    assert result.reason == "local_owner_changed" and result.counts is None
