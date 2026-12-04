from __future__ import annotations

import secrets
import sqlite3
from contextlib import closing
from dataclasses import asdict, replace
from datetime import timedelta
from types import SimpleNamespace

import pytest
from loguru import logger

from Tests.Personal_Context.installation import (
    ProvisionedPersonalContextRepository as PersonalContextRepository,
)
from Tests.Personal_Context.installation import prepare_installation, receipt_passphrase
from Tests.Personal_Context.test_purge_interview_cleanup import NOW, _case, _recovery
from Tests.Personal_Context.test_purge_inventory import _begin, _link
from Tests.Sync_Interop.test_personal_context_purge_cleanup import content, seed
from tldw_chatbook.Personal_Context.interview_draft_repository import (
    InterviewDraftRepository,
)
from tldw_chatbook.Personal_Context.key_protector import (
    InterviewPassphraseKeyProtector,
    PassphraseProfileKeyProtector,
    ProfileLockedError,
)
from tldw_chatbook.Personal_Context.link_key_custody import (
    InMemoryPersonalContextLinkKeyCustodian,
    link_key_custodian_id,
    link_key_reference,
)
from tldw_chatbook.Personal_Context.link_service import PersonalContextLinkService
from tldw_chatbook.Personal_Context.purge_models import (
    PersonalContextPurgeCustodyTarget,
)
from tldw_chatbook.Personal_Context.purge_service import cleanup_committed_purge
from tldw_chatbook.Personal_Context.service import PersonalContextService
from tldw_chatbook.Sync_Interop.local_first_sync_service import LocalFirstSyncService
from tldw_chatbook.Sync_Interop.personal_context_adapter import (
    PersonalContextSyncAdapter,
    PersonalContextSyncValidationError,
)
from tldw_chatbook.tldw_api import SyncV2Envelope
from tldw_chatbook.Utils.private_paths import secure_private_directory


def test_plaintext_never_appears_in_database_wal_or_sidecars_and_reopens(
    tmp_path, memory_protector, record_factory
) -> None:
    canary = "PROFILE-CANARY-DO-NOT-PERSIST-PLAINTEXT-8c58f6"
    db_path = tmp_path / "personal-context.db"
    repo = PersonalContextRepository(db_path, key_protector=memory_protector)
    manifest = repo.create_provisional_profile()

    keeper = repo._connect()
    keeper.execute("PRAGMA journal_mode=WAL")
    keeper.execute("BEGIN")
    keeper.execute("SELECT COUNT(*) FROM encrypted_objects").fetchone()

    record = record_factory(manifest.profile_id, value=canary)
    repo.commit_record_version(
        record,
        expected_version_id=None,
        outbox_body={"snapshot": canary + "-OUTBOX"},
    )
    repo.commit_runtime_policy("scope-global", {"policy": canary + "-POLICY"})
    repo.commit_scope_binding("scope-global", {"label": canary + "-BINDING"})

    durable_paths = [
        db_path,
        db_path.with_name(db_path.name + "-wal"),
        db_path.with_name(db_path.name + "-shm"),
        db_path.with_name(db_path.name + "-journal"),
    ]
    assert db_path.with_name(db_path.name + "-wal").exists()
    durable = b"".join(path.read_bytes() for path in durable_paths if path.exists())
    assert canary.encode() not in durable

    keeper.rollback()
    keeper.close()
    repo.close()
    reopened = PersonalContextRepository(db_path, key_protector=memory_protector)
    assert reopened.get_record(record.record_id) == record
    reopened.close()


def _passphrase_stores(root):
    return (
        PassphraseProfileKeyProtector(root / "profile.keys", receipt_passphrase),
        InterviewPassphraseKeyProtector(root / "draft-keys", receipt_passphrase),
    )


def _seed_purge_installation(root, draft_body):
    path = root / "profile.db"
    prepare_installation(path)
    secure_private_directory(root / "draft-keys", create=True, application_owned=True)
    keys, draft_keys = _passphrase_stores(root)
    repo = PersonalContextRepository(path, key_protector=keys)
    service = PersonalContextService(repo, clock=lambda: NOW)
    service.create_profile()
    registry = repo._purge_registry
    draft, _, _, owner, verifier, receipt = _case((repo, service, registry, keys, None))
    draft = InterviewDraftRepository(
        draft._path,
        key_protector=draft_keys,
        clock=lambda: NOW,
        owner=owner,
        generation=receipt.binding.linked_generation,
        lifecycle=registry.lifecycle,
        identity_provider=draft._identity_provider,
    )
    draft.save("target", draft_body, expires_at=NOW + timedelta(days=1))
    return repo, service, keys, (draft, draft_keys, registry, owner, verifier, receipt)


def _stage_link(registry, keys, binding):
    fields = PersonalContextLinkService._key_binding(asdict(binding))
    with registry.lifecycle.mutation(binding.owner):
        for kind in ("link_integrity", "link_storage"):
            registry.state_repository._record_personal_context_link_custody(
                PersonalContextPurgeCustodyTarget(
                    kind,
                    binding.owner,
                    binding=binding,
                    key_reference=link_key_reference(kind, **fields),
                    key_protector_id=link_key_custodian_id(keys),
                )
            )
        keys.stage(integrity_key=secrets.token_bytes(32), **fields)
        keys.load_or_create_storage_key(**fields)
    return fields


def _stage_sync_copy(state, adapter, record, binding, storage_key, *, retry=False):
    label = record.record_id
    envelope = adapter.build_envelope(
        entry=SimpleNamespace(object_type="record", object_id=label, outbox_id=label),
        body={"version": 1, "record": record.model_dump(mode="json")},
        dataset_id=binding.dataset_id,
        device_id=binding.device_id,
    )
    staged = adapter.protect_for_storage(envelope, storage_key=storage_key)
    sync_scope = {
        "server_profile_id": binding.server_profile_id,
        "authenticated_principal_id": binding.authenticated_principal_id,
        "workspace_scope": None,
        "dataset_id": binding.dataset_id,
    }
    state.enqueue_sync_v2_outbox_envelope(**sync_scope, envelope=staged)
    if retry:
        state.mark_sync_v2_outbox_push_results(
            **sync_scope,
            accepted=[],
            conflicts=[],
            rejected=[
                {"client_envelope_id": staged.client_envelope_id, "retryable": True}
            ],
        )
    [row] = state.list_sync_v2_outbox_entries(**sync_scope)
    if retry:
        assert row["attempt_count"] == 1 and row["status"] == "pending"
    retained = SyncV2Envelope.model_validate(row["envelope"])
    assert adapter.restore_from_storage(retained, storage_key=storage_key) == envelope
    state.record_sync_v2_remote_head(
        **sync_scope,
        domain=staged.domain,
        object_id=label,
        server_cursor=1,
        object_revision=1,
        payload_hash=staged.payload_hash,
    )
    state.record_sync_v2_conflict_review(
        **sync_scope,
        domain=staged.domain,
        item_label=label,
        cause="peer_changed",
        local_summary="Local version",
        remote_summary="Remote version",
        source_conflict_key=label,
        conflict_kind="version",
        recovery_options={"retry": "available"},
        details={"profile_id": binding.profile_id},
    )
    return retained


def _assert_no_plaintext(root, markers):
    hits = []
    for path in root.rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            hits.extend(
                (str(path.relative_to(root)), name)
                for name, marker in markers.items()
                if marker.encode() in data
            )
    assert not hits


def _row_copies(path, sql):
    with closing(sqlite3.connect(path)) as connection:
        connection.row_factory = sqlite3.Row
        return connection.execute(sql).fetchall()


def test_retained_content_is_unreadable_after_purge(
    tmp_path, monkeypatch, record_factory, proposal_factory
):
    from keyring.backends.fail import Keyring

    monkeypatch.setattr("keyring.get_keyring", Keyring)
    markers = {
        name: f"purge-{name}-{secrets.token_hex(16)}"
        for name in (
            "record",
            "proposal",
            "undo",
            "quarantine",
            "outbox",
            "draft",
            "stage",
            "retry",
        )
    }
    root = tmp_path / "installation"
    log_id = logger.add(tmp_path / "purge.log")
    try:
        _check_retained_content(root, markers, record_factory, proposal_factory)
        _assert_no_plaintext(tmp_path, markers)
    finally:
        logger.remove(log_id)


def _check_retained_content(root, markers, record_factory, proposal_factory):
    repo, service, keys, case = _seed_purge_installation(
        root, {"answer": markers["draft"]}
    )
    drafts, draft_keys, registry, owner, verifier, receipt = case
    state = registry.state_repository
    link = receipt.binding
    archived = replace(link, dataset_id="archived-dataset", device_id="archived-device")
    link_keys = InMemoryPersonalContextLinkKeyCustodian()
    bindings = [
        (link, _stage_link(registry, link_keys, link)),
        (archived, _stage_link(registry, link_keys, archived)),
    ]
    _link(registry, link)

    with closing(sqlite3.connect(repo.db_path)) as wal_reader:
        assert wal_reader.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        wal_reader.execute("BEGIN")
        wal_reader.execute("SELECT COUNT(*) FROM encrypted_objects").fetchone()
        scope = service.list_scopes()[0].scope_id
        for label in ("record", "undo", "quarantine"):
            record = record_factory(
                owner.profile_id, record_id=label, value=markers[label]
            ).model_copy(update={"scope_id": scope})
            repo.commit_record_version(record, expected_version_id=None)
            if label == "undo":
                service.delete_record(
                    record.record_id, expected_version_id=record.version_id
                )
                assert service.list_undo_ids()
            elif label == "quarantine":
                repo.quarantine_object(
                    "record", record.record_id, record.version_id, "integrity_failure"
                )
                assert repo.list_quarantine()[0].object_id == record.record_id
        proposal = proposal_factory(owner.profile_id)
        proposal = proposal.model_copy(
            update={
                "scope_id": scope,
                "proposed_record": record_factory(
                    owner.profile_id, value=markers["proposal"]
                ).model_copy(update={"scope_id": scope}),
            }
        )
        repo.commit_proposal(proposal)
        repo.commit_outbox_body(
            object_type="record",
            object_id="record",
            version_id="record-version-1",
            body={"body": markers["outbox"]},
        )
        assert repo.db_path.with_name("profile.db-wal").stat().st_size > 0
        _assert_no_plaintext(root, markers)

    staged_copies = []
    adapter = service.build_personal_context_sync_adapter(link.integrity_key_id)
    for (binding, fields), label in zip(bindings, ("stage", "retry"), strict=True):
        record = record_factory(owner.profile_id, record_id=label, value=markers[label])
        staged_copies.append(
            _stage_sync_copy(
                state,
                adapter,
                record,
                binding,
                link_keys.load_storage_key(**fields),
                retry=label == "retry",
            )
        )

    canonical_reference, _protector_id = repo._key_custody
    assert keys.load(canonical_reference) == repo._require_keys()
    canonical_copies = {}
    for row in _row_copies(repo.db_path, "SELECT * FROM encrypted_objects"):
        clear = repo._decrypt_row_authenticated(row)
        for label in ("record", "proposal", "undo", "quarantine", "outbox"):
            if label == "undo" and row["object_type"] != "undo":
                continue
            if markers[label].encode() in clear:
                canonical_copies[label] = row
    assert set(canonical_copies) == {
        "record",
        "proposal",
        "undo",
        "quarantine",
        "outbox",
    }
    [draft_copy] = _row_copies(drafts._path, "SELECT * FROM interview_drafts")
    assert drafts._authenticate_row(draft_copy).payload == {"answer": markers["draft"]}

    other = replace(owner, profile_id="unrelated-profile")
    other_draft = InterviewDraftRepository(
        drafts._path,
        key_protector=draft_keys,
        clock=lambda: NOW,
        owner=other,
        generation=0,
        lifecycle=registry.lifecycle,
        identity_provider=lambda: (other.profile_id, 0),
    )
    other_draft.save(
        "keep", {"answer": "unrelated draft"}, expires_at=NOW + timedelta(days=1)
    )
    keep_draft = _row_copies(
        drafts._path, "SELECT * FROM interview_drafts WHERE session_id = 'keep'"
    )
    assert len(keep_draft) == 1
    # These tables hold routing metadata or encrypted staging. No user body belongs in a head, conflict or link row.
    targets = content((state,))
    assert all(
        targets[name]
        for name in targets
        if name != "sync_v2_source_projection_receipts"
    )
    seed((state,), domain="notes.note", label="notes-keep")
    seed((state,), domain="chat.message", label="chat-keep")
    seed(
        (state,),
        principal="other-account",
        profile=other.profile_id,
        label="account-keep",
        device="other-device",
    )
    other_binding = replace(
        link,
        owner=other,
        profile_id=other.profile_id,
        server_profile_id="other-server",
        authenticated_principal_id="other-account",
        dataset_id="other-dataset",
        device_id="other-device",
    )
    other_fields = _stage_link(registry, link_keys, other_binding)
    kept_link_keys = (
        link_keys.load(**other_fields),
        link_keys.load_storage_key(**other_fields),
    )
    unrelated = {
        table: [row for row in rows if row not in targets[table]]
        for table, rows in content((state,)).items()
    }
    assert unrelated["sync_v2_local_outbox"]
    _assert_no_plaintext(root.parent, markers)

    runtime = LocalFirstSyncService(
        server_service=None,
        state_repository=state,
        local_store=None,
        personal_context_service=service,
        dataset_keys={
            binding.dataset_id: link_keys.load_storage_key(**fields)
            for binding, fields in [*bindings, (other_binding, other_fields)]
        },
    )
    runtime.personal_context_dataset_id = link.dataset_id
    _begin(case)
    result = cleanup_committed_purge(
        receipt,
        canonical=PersonalContextService.for_server_purge(
            owner=owner,
            lifecycle=registry.lifecycle,
            journal_verifier=verifier,
        ),
        interviews=_recovery(case),
        canonical_key_protector=keys,
        link_key_custodians=(link_keys,),
        runtime=runtime,
    )
    assert result.phase == "keys_removed"
    assert all(item.deleted for item in result.custody_targets)
    assert runtime.personal_context_service is None
    assert runtime.dataset_keys == {other_binding.dataset_id: kept_link_keys[1]}
    assert (
        link_keys.load(**other_fields),
        link_keys.load_storage_key(**other_fields),
    ) == kept_link_keys
    assert content((state,)) == unrelated
    assert not _row_copies(repo.db_path, "SELECT * FROM encrypted_objects")
    assert not _row_copies(repo.db_path, "SELECT * FROM local_undo")
    assert not _row_copies(repo.db_path, "SELECT * FROM encrypted_outbox")
    assert not _row_copies(repo.db_path, "SELECT * FROM quarantine")
    with pytest.raises(ProfileLockedError, match="Profile key material is unavailable"):
        _passphrase_stores(root)[0].load(canonical_reference)
    with pytest.raises(ProfileLockedError, match="Profile key material is unavailable"):
        drafts._authenticate_row(draft_copy)
    assert _row_copies(drafts._path, "SELECT * FROM interview_drafts") == keep_draft
    assert other_draft._authenticate_row(keep_draft[0]).payload == {
        "answer": "unrelated draft"
    }
    for row in canonical_copies.values():
        with pytest.raises(
            ProfileLockedError, match="Profile key material is unavailable"
        ):
            repo._decrypt_row_authenticated(row)
    for (_, fields), retained in zip(bindings, staged_copies, strict=True):
        with pytest.raises(ValueError, match="staged_integrity_key_binding_mismatch"):
            link_keys.load(**fields)
        with pytest.raises(
            ValueError, match="personal_context_staging_key_unavailable"
        ):
            link_keys.load_storage_key(**fields)
        with pytest.raises(
            PersonalContextSyncValidationError, match="personal_context_storage_invalid"
        ):
            PersonalContextSyncAdapter.restore_from_storage(
                retained, storage_key=kept_link_keys[1]
            )
    repo.close()
