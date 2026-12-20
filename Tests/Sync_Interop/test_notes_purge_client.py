"""The purge SDK must bind destructive operations to an authenticated replica and scope."""

from copy import deepcopy

import pytest

from tldw_chatbook.tldw_api.client import TLDWAPIClient
from tldw_chatbook.tldw_api.sync_schemas import SyncV2CapabilitiesResponse

SCOPE = dict(
    authority_id="home", owner_id="101", dataset_id="library", dataset_generation="g"
)
BARRIER = dict(
    scope=SCOPE,
    purge_id="purge-a",
    barrier_sequence=4,
    items=[dict(note_id="note", incarnation_id="original")],
)
PAGE = dict(barriers=[BARRIER], next_after=4, through=4, has_more=False)
PROOF = "da" * 32


def test_dataset_capability_retains_the_verified_home_identity():
    feature = dict(version=1, available=True, **SCOPE)
    result = SyncV2CapabilitiesResponse.model_validate(
        {"features": {"notes.purge.v1": feature}}
    )
    assert getattr(result, "features", {}).get("notes.purge.v1") == feature


class Wire(TLDWAPIClient):
    def __init__(self, response):
        self.response = response
        self.calls = []

    async def _request(self, method, endpoint, **kwargs):
        self.calls.append((method, endpoint, kwargs))
        return self.response


@pytest.mark.asyncio
async def test_barrier_feed_uses_device_proof_and_original_page_cut():
    client = Wire(PAGE)
    result = await client.get_notes_purge_barriers(
        scope=SCOPE, device_id="b", proof=PROOF, after=1, through=4, limit=2
    )
    assert result == PAGE
    assert client.calls == [
        (
            "GET",
            "/api/v1/sync/notes/purges/barriers",
            {
                "params": {
                    "dataset_id": "library",
                    "dataset_generation": "g",
                    "device_id": "b",
                    "after": 1,
                    "through": 4,
                    "limit": 2,
                },
                "headers": {"X-Notes-Replica-Proof": PROOF},
            },
        )
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "alien",
        "duplicate",
        "skipped",
        "changed_cut",
        "future_ack",
        "empty_more",
        "body",
        "boolean",
        "repeated_note",
    ],
)
async def test_invalid_barrier_page_is_rejected_before_any_owner_sees_it(case):
    page = deepcopy(PAGE)
    barrier = page["barriers"][0]
    if case == "alien":
        barrier["scope"]["owner_id"] = "other"
    elif case == "duplicate":
        page["barriers"].append(barrier)
    elif case == "skipped":
        page["next_after"] = 3
    elif case == "changed_cut":
        page["through"] = 5
    elif case == "future_ack":
        page["acknowledged_through"] = 5
    elif case == "empty_more":
        page.update(barriers=[], has_more=True)
    elif case == "body":
        barrier["items"][0]["content"] = "unrequested"
    elif case == "boolean":
        barrier["barrier_sequence"] = True
    else:
        barrier["items"].append(barrier["items"][0])
    with pytest.raises(ValueError):
        await Wire(page).get_notes_purge_barriers(
            scope=SCOPE, device_id="b", proof=PROOF, after=1, through=4, limit=2
        )


@pytest.mark.asyncio
async def test_own_commit_checks_returned_barrier_against_preview_before_install():
    selected = {"note_id": "chosen", "incarnation_id": "original"}
    client = Wire(
        dict(
            purge_id="purge-a",
            barrier_sequence=4,
            barrier_state="accepted",
            barrier=BARRIER,
        )
    )
    with pytest.raises(ValueError):
        await client.commit_notes_purge(
            body=dict(
                dataset_id="library",
                device_id="a",
                plan_id="p",
                consent_id="c",
                confirmed=True,
            ),
            proof=PROOF,
            idempotency_key="request",
            scope=SCOPE,
            selected=[selected],
        )


def test_install_proof_is_never_created_by_reading_a_restored_device():
    from tldw_chatbook.Sync_Interop.notes_purge_sync import replica_proof

    class Keys:
        def __init__(self):
            self.values = {}

        def get_password(self, service, name):
            return self.values.get((service, name))

        def set_password(self, service, name, value):
            self.values[service, name] = value

    keys = Keys()
    assert replica_proof("home", "account", "device", keyring_backend=keys) is None
    assert not keys.values
    original = replica_proof(
        "home", "account", "device", create=True, keyring_backend=keys
    )
    assert len(original) == 64
    assert replica_proof("home", "account", "device", keyring_backend=keys) == original
    assert replica_proof("home", "other", "device", keyring_backend=keys) is None


def test_scoped_cleanup_preserves_another_accounts_copy(tmp_path):
    import json
    from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository

    state = SyncStateRepository(tmp_path / "state.db")
    for principal in ("account", "other"):
        for wire in ("selected", "keep"):
            state.record_sync_v2_conflict_review(
                server_profile_id="home",
                authenticated_principal_id=principal,
                workspace_scope=None,
                dataset_id="dataset",
                domain="notes.note",
                item_label=wire,
                cause="collision",
                local_summary="private local content",
                remote_summary="private peer content",
                source_conflict_key=wire,
                conflict_kind="both_changed",
                recovery_options={},
                details={"object_id": wire},
            )
    state.discard_confirmed_note_history(
        server_profile_id="home",
        authenticated_principal_id="account",
        workspace_scope=None,
        dataset_id="dataset",
        note_ids=["selected"],
    )
    with state.transaction() as conn:
        assert {
            (r[0], json.loads(r[1])["object_id"])
            for r in conn.execute(
                "SELECT authenticated_principal_id,details FROM sync_v2_conflict_reviews"
            )
        } == {("account", "keep"), ("other", "keep"), ("other", "selected")}


def test_strict_projection_cleanup_cannot_ack_a_failed_index_delete(monkeypatch):
    from types import SimpleNamespace
    from tldw_chatbook.RAG_Search import ingestion_indexing as indexing

    def fail_delete(document):
        raise OSError("unavailable")

    monkeypatch.setattr(
        indexing,
        "peek_shared_rag_service",
        lambda: SimpleNamespace(
            vector_store=SimpleNamespace(delete_document=fail_delete)
        ),
    )
    with pytest.raises(OSError):
        indexing.remove_purged_note_projection("selected", strict=True)


def test_unreadable_file_sync_store_keeps_replica_ack_pending(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from tldw_chatbook import config
    from tldw_chatbook.RAG_Search import ingestion_indexing as indexing
    from tldw_chatbook.Sync_Interop.notes_purge_sync import (
        NotesPurgeSync,
        PurgeUnavailable,
    )

    source = tmp_path / "notes.db"
    source.touch()
    stat = source.stat()
    writer = SimpleNamespace(path=source, identity=(stat.st_dev, stat.st_ino))
    state = tmp_path / "unreadable-store"
    state.mkdir()
    monkeypatch.setattr(config, "get_chachanotes_db_path", lambda: source)
    monkeypatch.setattr(config, "get_notes_sync_state_db_path", lambda: state)
    monkeypatch.setattr(
        indexing, "remove_purged_note_projection", lambda *args, **kw: None
    )
    with pytest.raises(PurgeUnavailable):
        NotesPurgeSync._clean_selected_projection(
            SimpleNamespace(writer=writer), "note"
        )


def test_only_the_confirmed_notes_attachment_receipts_are_removed(tmp_path):
    from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository

    state = SyncStateRepository(tmp_path / "state.db")
    scope = dict(
        server_profile_id="home",
        authenticated_principal_id="owner",
        dataset_id="ds",
        workspace_scope=None,
    )
    for attachment, domain, parent in (
        ("a", "notes.note", "selected"),
        ("b", "notes.note", "keep"),
        ("c", "chat.conversation", "selected"),
    ):
        payload = {
            "attachment_id": attachment,
            "parent_domain": domain,
            "parent_object_id": parent,
        }
        state.enqueue_sync_v2_outbox_envelope(
            **scope,
            envelope={
                "domain": "attachment.ref",
                "adapter_version": 2,
                "object_id": attachment,
                "parent_id": parent,
                "client_envelope_id": attachment,
                "dataset_id": "ds",
                "operation": "upsert",
                "payload": payload,
                "payload_hash": "a" * 64,
            },
        )
        state.record_sync_v2_remote_head(
            **scope,
            domain="attachment.ref",
            object_id=attachment,
            server_cursor=1,
            object_revision=1,
            payload_hash="a" * 64,
        )
    state.discard_confirmed_note_history(**scope, note_ids=["selected"])
    assert {
        r["client_envelope_id"] for r in state.list_sync_v2_outbox_entries(**scope)
    } == {"b", "c"}
    assert (
        state.get_sync_v2_remote_head(**scope, domain="attachment.ref", object_id="a")
        is None
    )
    assert (
        state.get_sync_v2_remote_head(**scope, domain="attachment.ref", object_id="c")
        is not None
    )


def test_status_discloses_unverified_membership_after_an_old_home_restore():
    from tldw_chatbook.Library.notes_purge_status import progress_text

    text = progress_text(
        {
            "state": "accepted",
            "status": {
                "membership_recovered": False,
                "server_cleanup": "complete",
                "peers": [{"device_id": "a", "state": "owner_applied"}],
            },
        }
    )
    assert "original device list" in text and "after recovery" in text


def test_status_distinguishes_waiting_online_shared_bytes_and_retrying_cleanup():
    from tldw_chatbook.Library.notes_purge_status import progress_text

    text = progress_text(
        {
            "state": "accepted",
            "status": {
                "peers": [
                    {"device_id": "a", "state": "owner_applied"},
                    {"device_id": "b", "state": "pending_online"},
                ],
                "server_cleanup": "failed_retryable",
                "managed_bytes": "retained_shared",
            },
        }
    )
    assert "1 of 2 devices verified" in text and "1 online" in text
    assert "retry" in text and "shared attachment" in text


def test_status_distinguishes_a_saved_receipt_and_policy_retained_bytes():
    from tldw_chatbook.Library.notes_purge_status import progress_text

    assert "current device progress is unavailable" in progress_text(
        {"state": "accepted"}
    )
    status = {
        "peers": [],
        "server_cleanup": "complete",
        "managed_bytes": "retained_policy",
    }
    assert "retention policy" in progress_text({"state": "accepted", "status": status})
