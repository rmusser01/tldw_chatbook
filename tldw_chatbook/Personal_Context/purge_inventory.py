"""Compose non-destructive owner inventory before any cleanup loses references."""

from __future__ import annotations

from dataclasses import replace

from .interview_draft_repository import InterviewDraftRepository
from .purge_journal import PurgeJournalError
from .purge_models import (
    PURGE_JOURNAL_PHASES,
    PersonalContextPurgeCustodyTarget,
    PersonalContextPurgeJournal,
    PersonalContextPurgeReceipt,
)
from .repository import PersonalContextRepository


def complete_purge_inventory(
    receipt: PersonalContextPurgeReceipt,
    *,
    canonical: PersonalContextRepository,
    interviews: InterviewDraftRepository,
) -> PersonalContextPurgeJournal:
    """Seal exact proved custody under shared admission; never destroy or ACK.

    Mandatory recovery owners share one fixed registry/verifier. Existing
    complete proof is reused after interruption, never rebuilt from missing
    source rows. Unproved retained bindings stay fenced for explicit resolution.
    """
    if (
        not isinstance(receipt, PersonalContextPurgeReceipt)
        or not isinstance(canonical, PersonalContextRepository)
        or not isinstance(interviews, InterviewDraftRepository)
        or not canonical._purge_recovery_only
        or not interviews._purge_recovery_only
        or canonical._owner != receipt.binding.owner
        or interviews._owner != canonical._owner
        or interviews._lifecycle is not canonical._lifecycle
        or interviews._purge_verifier is not canonical._purge_verifier
    ):
        raise PurgeJournalError()
    lifecycle, verifier = canonical._lifecycle, canonical._purge_verifier
    with lifecycle.mutation(receipt.binding.owner):
        current = verifier.require_committed(
            receipt, allowed_phases=PURGE_JOURNAL_PHASES, require_inventory=False
        )
        if current.inventory_complete:
            return current
        bindings = lifecycle.state_repository.resolve_personal_context_purge_bindings(
            receipt=receipt, lifecycle=lifecycle, journal_verifier=verifier
        )
        history = {
            (target.binding, target.owner_kind): target
            for target in lifecycle.state_repository.list_personal_context_link_custody()
            if target.owner == receipt.binding.owner
        }
        targets = (
            (canonical.canonical_purge_custody_target(receipt),)
            + interviews.purge_custody_targets(
                owner=receipt.binding.owner,
                generation=receipt.binding.linked_generation,
            )
            + tuple(
                history.get(
                    (binding, kind),
                    PersonalContextPurgeCustodyTarget(
                        owner_kind=kind, owner=binding.owner, binding=binding
                    ),
                )
                for binding in bindings
                for kind in ("link_integrity", "link_storage")
            )
        )
        complete = replace(current, inventory_complete=True, custody_targets=targets)
        objects = canonical.validate_purge_inventory(journal=complete)
        if (
            lifecycle.state_repository.resolve_personal_context_purge_bindings(
                receipt=receipt,
                lifecycle=lifecycle,
                journal_verifier=verifier,
                canonical_objects=objects,
            )
            != bindings
        ):
            raise PurgeJournalError()
        # All SQL snapshots are closed before receipt custody; FULL commit owns
        # the final CAS while installation serialization remains held.
        lifecycle.state_repository.complete_personal_context_purge_inventory(
            receipt=receipt, sealed_journal=verifier._protector.seal(complete)
        )
        return verifier.require_committed(receipt, allowed_phases=("received",))
