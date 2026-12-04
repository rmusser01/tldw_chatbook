"""Abrupt process exit must leave original purge owners recoverable."""

from __future__ import annotations

import json
import multiprocessing
import os
import secrets
from unittest.mock import patch

import pytest
from keyring.backends.fail import Keyring
from loguru import logger

from Tests.Personal_Context.installation import receipt_passphrase
from Tests.Personal_Context.test_purge_inventory import _begin, _link
from Tests.Personal_Context.test_repository_plaintext_canary import (
    _assert_no_plaintext,
    _passphrase_stores,
    _row_copies,
    _seed_purge_installation,
    _stage_link,
    _stage_sync_copy,
)
from Tests.Sync_Interop.test_personal_context_dispatcher import _record
from Tests.Sync_Interop.test_personal_context_purge_cleanup import content, seed
from tldw_chatbook.Personal_Context.interview_draft_repository import (
    InterviewDraftRepository,
)
from tldw_chatbook.Personal_Context.key_protector import (
    PassphraseProfileKeyProtector,
    ProfileLockedError,
)
from tldw_chatbook.Personal_Context.link_key_custody import (
    InMemoryPersonalContextLinkKeyCustodian,
)
from tldw_chatbook.Personal_Context.purge_journal import PurgeJournalVerifier
from tldw_chatbook.Personal_Context.purge_models import PersonalContextOwner
from tldw_chatbook.Personal_Context.purge_registry import open_purge_registry
from tldw_chatbook.Personal_Context.purge_service import cleanup_committed_purge
from tldw_chatbook.Personal_Context.repository import PersonalContextRepository
from tldw_chatbook.Personal_Context.service import PersonalContextService
from tldw_chatbook.Sync_Interop.local_first_sync_service import LocalFirstSyncService

_CRASH_EXIT = 73


def _resume(root, registry, receipt, link_keys):
    state, lifecycle = registry.state_repository, registry.lifecycle
    owner = receipt.binding.owner
    verifier = PurgeJournalVerifier(
        lifecycle=lifecycle, receipt_protector=registry.receipt_protector
    )
    canonical_keys, draft_keys = _passphrase_stores(root)
    return cleanup_committed_purge(
        receipt,
        canonical=PersonalContextService.for_server_purge(
            owner=owner, lifecycle=lifecycle, journal_verifier=verifier
        ),
        interviews=InterviewDraftRepository.for_server_purge(
            root / "tldw_chatbook_personal_context_interviews.db",
            key_protector=draft_keys,
            owner=owner,
            lifecycle=lifecycle,
            journal_verifier=verifier,
        ),
        canonical_key_protector=canonical_keys,
        link_key_custodians=(link_keys,),
        runtime=LocalFirstSyncService(
            server_service=None, state_repository=state, local_store=None
        ),
    )


def _crash_worker(root, phase, custody_id, marker):
    logger.add(root.parent / "worker.log")
    with patch("keyring.get_keyring", Keyring):
        repo, service, _, case = _seed_purge_installation(root, {"answer": marker})
        _, _, registry, _, _, receipt = case
        state = registry.state_repository
        link_keys = InMemoryPersonalContextLinkKeyCustodian()
        link_keys._custody_id = custody_id
        fields = _stage_link(registry, link_keys, receipt.binding)
        seed((state,), domain="notes.note", label="notes-keep")
        (root / "unrelated-sync.json").write_text(
            json.dumps(content((state,))), encoding="utf-8"
        )
        _link(registry, receipt.binding)
        _stage_sync_copy(
            state,
            service.build_personal_context_sync_adapter(
                receipt.binding.integrity_key_id
            ),
            _record(receipt.binding.profile_id, value=marker),
            receipt.binding,
            link_keys.load_storage_key(**fields),
            retry=True,
        )
        _begin(case)
        if phase == "received":
            os._exit(_CRASH_EXIT)
        advance = state.advance_personal_context_purge

        def exit_before_checkpoint(**kwargs):
            next_phase = kwargs["phase"]
            if next_phase == phase or (
                phase == "canonical_key_unlinked"
                and next_phase == kwargs["expected_phase"] == "sync_removed"
            ):
                os._exit(_CRASH_EXIT)
            return advance(**kwargs)

        with patch.object(
            state, "advance_personal_context_purge", exit_before_checkpoint
        ):
            _resume(root, registry, receipt, link_keys)
        repo.close()


def _open_checkpoint(root):
    path = root / "profile.db"
    registry = open_purge_registry(
        data_dir=root, canonical_db_path=path, passphrase_provider=receipt_passphrase
    )
    (record,) = registry.lifecycle.committed_records(
        PersonalContextOwner(str(path), "discovery"), installation_only=True
    )
    return registry, registry.receipt_protector.open(
        record.sealed_journal, binding=record.binding
    )


@pytest.mark.parametrize(
    ("boundary", "phase", "retained"),
    [
        ("received", "received", (True, True, True, True)),
        ("canonical_removed", "received", (False, True, True, True)),
        ("drafts_removed", "canonical_removed", (False, False, True, True)),
        ("sync_removed", "drafts_removed", (False, False, False, True)),
        ("canonical_key_unlinked", "sync_removed", (False, False, False, False)),
        ("keys_removed", "sync_removed", (False, False, False, False)),
    ],
)
def test_purge_restarts_after_owner_commit(
    tmp_path, monkeypatch, boundary, phase, retained
):
    monkeypatch.setattr("keyring.get_keyring", Keyring)
    root = tmp_path / "installation"
    custody_id, marker = secrets.token_hex(32), secrets.token_hex(16)
    process = multiprocessing.get_context("spawn").Process(
        target=_crash_worker, args=(root, boundary, custody_id, marker)
    )
    process.start()
    try:
        process.join(timeout=150)
        assert process.exitcode == _CRASH_EXIT
    finally:
        if process.is_alive():
            process.kill()
            process.join(timeout=10)
        process.close()

    registry, before = _open_checkpoint(root)
    assert before.phase == phase
    assert before.inventory_complete is (boundary != "received")
    if boundary == "canonical_key_unlinked":
        assert not next(
            t for t in before.custody_targets if t.owner_kind == "canonical"
        ).deleted
    elif boundary == "keys_removed":
        assert all(t.deleted for t in before.custody_targets)
    path = root / "profile.db"
    draft_path = root / "tldw_chatbook_personal_context_interviews.db"
    _, drafts_retained, sync_retained, _ = retained
    unrelated_sync = json.loads(
        (root / "unrelated-sync.json").read_text(encoding="utf-8")
    )
    sync_before = content((registry.state_repository,))
    for table, rows in sync_before.items():
        assert [
            list(row) for row in rows if list(row) in unrelated_sync[table]
        ] == unrelated_sync[table]
        owned = table != "sync_v2_source_projection_receipts"
        assert len(rows) - len(unrelated_sync[table]) == int(sync_retained and owned)
    assert (
        bool(_row_copies(path, "SELECT 1 FROM encrypted_objects")),
        bool(_row_copies(draft_path, "SELECT 1 FROM interview_drafts")),
        bool(
            _row_copies(
                registry.state_repository.db_path,
                "SELECT 1 FROM personal_context_link_state",
            )
        ),
        (root / "profile.keys").is_file(),
    ) == retained
    assert bool(list((root / "draft-keys").glob("*.keys"))) is drafts_retained
    _assert_no_plaintext(tmp_path, {"worker-draft": marker})

    # The worker's volatile keys died with it. Rebuild only the test custody identity.
    link_keys = InMemoryPersonalContextLinkKeyCustodian()
    link_keys._custody_id = custody_id
    if boundary == "canonical_key_unlinked":

        def unexpected_create(*_args, **_kwargs):
            pytest.fail("Recovery tried to create a passphrase key")

        monkeypatch.setattr(
            PassphraseProfileKeyProtector, "load_or_create", unexpected_create
        )
    result = _resume(root, registry, before.receipt, link_keys)
    persisted_registry, persisted = _open_checkpoint(root)
    assert persisted == result and result.phase == "keys_removed"
    assert result.receipt == before.receipt and result.applied_at == before.applied_at
    assert {target.owner_kind for target in result.custody_targets} == {
        "canonical",
        "interview",
        "link_integrity",
        "link_storage",
    }
    assert all(target.deleted for target in result.custody_targets)
    assert _resume(root, persisted_registry, before.receipt, link_keys) == persisted
    assert not (root / "profile.keys").exists()
    assert not list((root / "draft-keys").glob("*.keys"))
    assert not _row_copies(path, "SELECT 1 FROM encrypted_objects")
    assert not _row_copies(draft_path, "SELECT 1 FROM interview_drafts")
    assert (
        json.loads(json.dumps(content((persisted_registry.state_repository,))))
        == unrelated_sync
    )
    with pytest.raises(ProfileLockedError, match="personal_context_purge_fenced"):
        PersonalContextRepository(
            path,
            key_protector=_passphrase_stores(root)[0],
            receipt_passphrase_provider=receipt_passphrase,
        )
    _assert_no_plaintext(tmp_path, {"worker-draft": marker})
