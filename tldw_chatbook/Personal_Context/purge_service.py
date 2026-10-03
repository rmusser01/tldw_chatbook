"""Settle authenticated local purge owners; no transport or acknowledgment."""

from __future__ import annotations

import hmac
from dataclasses import asdict, replace

from tldw_chatbook.Sync_Interop.local_first_sync_service import LocalFirstSyncService
from tldw_chatbook.Sync_Interop.personal_context_dispatcher import (
    PersonalContextOutboxDispatcher,
)
from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository

from .interview_draft_repository import InterviewDraftRepository
from .key_protector import (
    KeyringProfileKeyProtector,
    ProfileKeyProtector,
    ProfileLockedError,
    canonical_key_protector_id,
)
from .link_key_custody import (
    PersonalContextLinkKeyCustodian,
    delete_purge_link_key,
    link_key_custodian_id,
    link_key_reference,
)
from .link_service import PersonalContextLinkService
from .purge_inventory import complete_purge_inventory
from .purge_journal import PurgeJournalError
from .purge_models import (
    PURGE_JOURNAL_PHASES,
    PersonalContextPurgeJournal,
    PersonalContextPurgeReceipt,
    canonical_profile_key_reference,
)
from .repository import PersonalContextRepository
from .service import PersonalContextService


def cleanup_committed_purge(
    receipt: PersonalContextPurgeReceipt,
    *,
    canonical: PersonalContextService,
    interviews: InterviewDraftRepository,
    canonical_key_protector: ProfileKeyProtector | None,
    link_key_custodians: tuple[PersonalContextLinkKeyCustodian, ...],
    runtime: LocalFirstSyncService,
) -> PersonalContextPurgeJournal:
    """Preflight custody, retire owned runtime, then checkpoint existing owners.

    All selected stores must match sealed provenance before any content is lost.
    Cleanup retains installation serialization, never SQL over custody I/O.
    Interruptions propagate without advancing the failed checkpoint. Terminal
    recovery needs only independently protected control proof, not content keys.
    This synchronous owner boundary cannot send an ACK or perform ordinary Sync.
    """
    if (
        not isinstance(receipt, PersonalContextPurgeReceipt)
        or not isinstance(canonical, PersonalContextService)
        or not isinstance(interviews, InterviewDraftRepository)
        or not isinstance(runtime, LocalFirstSyncService)
        or type(runtime.dataset_keys) is not dict
        or type(link_key_custodians) is not tuple
        or len(link_key_custodians) > 512
    ):
        raise PurgeJournalError()
    repository = canonical._repository
    if (
        not isinstance(repository, PersonalContextRepository)
        or not repository._purge_recovery_only
        or repository._owner != receipt.binding.owner
        or interviews._owner != repository._owner
        or interviews._lifecycle is not repository._lifecycle
        or interviews._purge_verifier is not repository._purge_verifier
        or not interviews._purge_recovery_only
        or not isinstance(runtime.state_repository, SyncStateRepository)
        or runtime.state_repository.db_path
        != repository._lifecycle.state_repository.db_path
    ):
        raise PurgeJournalError()
    lifecycle, verifier = repository._lifecycle, repository._purge_verifier
    state = lifecycle.state_repository
    with lifecycle.mutation(receipt.binding.owner):
        journal = complete_purge_inventory(
            receipt, canonical=repository, interviews=interviews
        )
        cached = runtime.personal_context_service
        if cached is None:
            if (
                runtime.personal_context_dataset_id is not None
                or runtime.personal_context_outbox_dispatcher is not None
            ):
                raise PurgeJournalError()
        elif not isinstance(cached, PersonalContextService) or not isinstance(
            cached._repository, PersonalContextRepository
        ):
            raise PurgeJournalError()
        retire = cached is not None and (
            cached._repository.db_path == repository.db_path
            and cached._repository._owner_binding_ready
            and cached._repository._bound_identity is not None
            and cached._repository._bound_identity[0] == receipt.binding.profile_id
        )
        if retire:
            if (
                runtime.personal_context_dataset_id is not None
                and runtime.personal_context_dataset_id
                not in {
                    target.binding.dataset_id
                    for target in journal.custody_targets
                    if target.binding is not None
                }
            ):
                raise PurgeJournalError()
            dispatcher = runtime.personal_context_outbox_dispatcher
            if dispatcher is not None and (
                not isinstance(dispatcher, PersonalContextOutboxDispatcher)
                or dispatcher._repository is not cached._repository
            ):
                raise PurgeJournalError()
        custodians = {}
        if journal.phase not in {"keys_removed", "acknowledged"}:
            interviews.preflight_server_purge(journal=journal)
            if isinstance(canonical_key_protector, KeyringProfileKeyProtector):
                raise ProfileLockedError("canonical_key_custody_unproven")
            canonical_id = canonical_key_protector_id(
                canonical_key_protector, canonical_db_path=repository.db_path
            )
            custodians = {
                link_key_custodian_id(value): value for value in link_key_custodians
            }
            for target in journal.custody_targets:
                if target.owner_kind == "canonical":
                    if (
                        target.key_reference
                        != canonical_profile_key_reference(receipt.binding.owner)
                        or target.key_protector_id != canonical_id
                    ):
                        raise PurgeJournalError()
                elif target.owner_kind == "interview":
                    interviews._require_custody(
                        target.key_reference,
                        target.key_protector_id,
                        session_id=target.session_id,
                        purge=True,
                    )
                else:
                    if (
                        target.key_protector_id not in custodians
                        or target.key_reference
                        != link_key_reference(
                            target.owner_kind,
                            **PersonalContextLinkService._key_binding(
                                asdict(target.binding)
                            ),
                        )
                    ):
                        raise ProfileLockedError("link_key_custody_unproven")
        cached_keys = {}
        for target in journal.custody_targets:
            if target.owner_kind != "link_storage":
                continue
            dataset_id = target.binding.dataset_id
            if dataset_id not in runtime.dataset_keys:
                continue
            key = runtime.dataset_keys[dataset_id]
            if (
                journal.phase in {"keys_removed", "acknowledged"}
                or target.deleted
                or type(key) is not bytes
                or len(key) != 32
            ):
                raise ProfileLockedError("link_runtime_key_custody_unproven")
            try:
                stored_key = custodians[target.key_protector_id].load_storage_key(
                    **PersonalContextLinkService._key_binding(asdict(target.binding))
                )
            except ValueError:
                raise ProfileLockedError("link_runtime_key_custody_unproven") from None
            if not hmac.compare_digest(key, stored_key):
                raise ProfileLockedError("link_runtime_key_custody_unproven")
            cached_keys[dataset_id] = key
        # PC producers share this lifecycle; never retire a label without key proof.
        for dataset_id, key in cached_keys.items():
            if runtime.dataset_keys.get(dataset_id) is not key:
                raise ProfileLockedError("link_runtime_key_custody_unproven")
        for dataset_id in cached_keys:
            del runtime.dataset_keys[dataset_id]
        if retire:
            cached._repository._keys = None
            runtime.invalidate_personal_context_runtime()
        if journal.phase in {"keys_removed", "acknowledged"}:
            return journal

        def checkpoint(phase: str, *, deleted: frozenset[str] = frozenset()) -> None:
            nonlocal journal
            updated = replace(
                journal,
                phase=phase,
                custody_targets=tuple(
                    replace(target, deleted=True)
                    if target.custody_reference in deleted
                    else target
                    for target in journal.custody_targets
                ),
            )
            state.advance_personal_context_purge(
                receipt=receipt,
                expected_phase=journal.phase,
                phase=phase,
                sealed_journal=verifier._protector.seal(updated),
            )
            journal = verifier.require_committed(receipt, allowed_phases=(phase,))

        if journal.phase == "received":
            canonical.apply_confirmed_server_purge(receipt)
            checkpoint("canonical_removed")
        if journal.phase == "canonical_removed":
            interviews.fence_server_purge(journal=journal)
            interviews.destroy_server_purge_drafts(journal=journal)
            checkpoint(
                "drafts_removed",
                deleted=frozenset(
                    target.custody_reference
                    for target in journal.custody_targets
                    if target.owner_kind == "interview"
                ),
            )
        if journal.phase == "drafts_removed":
            state.remove_personal_context_sync_content(
                receipt=receipt, lifecycle=lifecycle, journal_verifier=verifier
            )
            checkpoint("sync_removed")
        if journal.phase != "sync_removed":
            raise PurgeJournalError()
        for target in journal.custody_targets:
            if target.deleted:
                continue
            if target.owner_kind == "canonical":
                canonical.delete_confirmed_server_purge_key(
                    receipt, key_protector=canonical_key_protector
                )
            elif target.owner_kind in {"link_integrity", "link_storage"}:
                delete_purge_link_key(
                    receipt=receipt,
                    target=target,
                    custodian=custodians[target.key_protector_id],
                    lifecycle=lifecycle,
                    journal_verifier=verifier,
                )
            else:
                raise PurgeJournalError()
            checkpoint("sync_removed", deleted=frozenset({target.custody_reference}))
        checkpoint("keys_removed")
        return verifier.require_committed(receipt, allowed_phases=PURGE_JOURNAL_PHASES)
