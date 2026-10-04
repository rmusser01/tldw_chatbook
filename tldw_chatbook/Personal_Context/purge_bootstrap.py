"""Installation-only discovery and explicit purge control composition."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from tldw_chatbook.runtime_policy.server_event_scope import (
    event_principal_id_from_active_context,
)
from tldw_chatbook.runtime_policy.server_parity_state import SYNC_STATE_DB_FILENAME
from tldw_chatbook.Sync_Interop.local_first_sync_service import LocalFirstSyncService
from tldw_chatbook.Sync_Interop.server_sync_service import ServerSyncService
from tldw_chatbook.Utils.private_paths import verify_trusted_directory

from .interview_draft_repository import InterviewDraftRepository
from .key_protector import KeyringProfileKeyProtector, ProfileKeyProtector
from .link_key_custody import (
    KeyringPersonalContextLinkKeyCustodian,
    PersonalContextLinkKeyCustodian,
)
from .purge_journal import PurgeJournalError, PurgeJournalVerifier
from .purge_models import (
    PURGE_JOURNAL_PHASES,
    PersonalContextOwner,
    PersonalContextPurgeBinding,
    PersonalContextPurgeJournal,
    PersonalContextPurgeResult,
)
from .purge_registry import PersonalContextPurgeRegistry
from .purge_service import PersonalContextPurgeService
from .service import PersonalContextService


def discover_purge_journal(
    registry: PersonalContextPurgeRegistry, *, canonical_db_path: str | Path
) -> PersonalContextPurgeJournal | None:
    """Authenticate every path-first control record without content or peers.

    Ambiguous installations remain fenced; neither selected server nor a new
    caller profile ID can hide an existing committed decision.
    """

    if not isinstance(registry, PersonalContextPurgeRegistry):
        raise PurgeJournalError()
    owner = PersonalContextOwner(str(canonical_db_path), "registry-discovery")
    state = registry.state_repository
    if (
        not state.is_durable
        or state.db_path
        != Path(owner.canonical_db_path).with_name(SYNC_STATE_DB_FILENAME)
        or registry.lifecycle.state_repository is not state
        or state._require_purge_custody() is not registry.receipt_protector
    ):
        raise PurgeJournalError()
    posture = verify_trusted_directory(
        state.db_path.parent / "personal_context_purge_receipts",
        allow_shared_sticky=False,
        synchronize_parents=True,
    )
    if posture.directory_identity != registry.receipt_directory_identity:
        raise PurgeJournalError()
    with registry.lifecycle.mutation(owner):
        records = registry.lifecycle.committed_records(owner, installation_only=True)
        journals = tuple(
            registry.receipt_protector.open(
                record.sealed_journal, binding=record.binding
            )
            for record in records
        )
        if not journals:
            return None
        if len(journals) != 1:
            raise PurgeJournalError()
        return PurgeJournalVerifier(
            lifecycle=registry.lifecycle, receipt_protector=registry.receipt_protector
        ).require_committed(
            journals[0].receipt,
            allowed_phases=PURGE_JOURNAL_PHASES,
            require_inventory=False,
        )


def local_purge_status(
    journal: PersonalContextPurgeJournal | None,
) -> PersonalContextPurgeResult:
    """Return only bounded content-free status, never an admission capability."""

    if journal is None:
        return PersonalContextPurgeResult("no_barrier")
    return PersonalContextPurgeResult(
        "acknowledged" if journal.phase == "acknowledged" else "retry_required",
        journal.receipt.purge_generation,
    )


def build_purge_custodians() -> tuple[
    ProfileKeyProtector,
    ProfileKeyProtector,
    tuple[PersonalContextLinkKeyCustodian, ...],
]:
    """Select configured existing routes without key loads, creation or adoption.

    Native construction is not proof of erasure. The original owning cleanup
    APIs must still authenticate each recorded custody target before deletion.
    """

    return (
        KeyringProfileKeyProtector(),
        KeyringProfileKeyProtector(),
        (KeyringPersonalContextLinkKeyCustodian(),),
    )


def _live_purge_binding(
    registry: PersonalContextPurgeRegistry,
    *,
    canonical_db_path: str | Path,
    server_service: ServerSyncService,
) -> PersonalContextPurgeBinding:
    provider = server_service.client_provider
    state, revision = provider.runtime_context.snapshot()
    if (
        state.active_source != "server"
        or not state.server_configured
        or state.server_auth_state != "authenticated"
        or not state.active_server_id
    ):
        raise PurgeJournalError()
    principal = event_principal_id_from_active_context(provider.get_active_context())
    owner = PersonalContextOwner(str(canonical_db_path), "registry-discovery")
    with registry.lifecycle.mutation(owner):
        # Authenticate the whole history before filtering. A mutable link alone
        # cannot supply a profile identity or invent a linked generation.
        history = registry.state_repository.list_personal_context_link_custody()
        link = registry.state_repository.get_personal_context_link_state(
            server_profile_id=state.active_server_id,
            authenticated_principal_id=principal,
        )
        if link is None or link.get("state") not in {"complete", "attention_required"}:
            raise PurgeJournalError()
        bindings = {
            target.binding
            for target in history
            if target.owner.canonical_db_path == owner.canonical_db_path
            and target.binding is not None
            and target.binding.server_profile_id == state.active_server_id
            and target.binding.authenticated_principal_id == principal
            and target.owner_kind == "link_integrity"
            and target.key_reference is not None
            and target.key_protector_id is not None
            and target.binding.linked_generation == link.get("purge_generation")
            and all(
                getattr(target.binding, name) == link.get(name)
                for name in (
                    "authority_id",
                    "dataset_id",
                    "device_id",
                    "profile_id",
                    "integrity_key_id",
                    "key_record_id",
                )
            )
        }
        if len(bindings) != 1:
            raise PurgeJournalError()
        binding = bindings.pop()
        if not any(
            target.binding == binding
            and target.owner_kind == "link_storage"
            and target.key_reference is not None
            and target.key_protector_id is not None
            for target in history
        ):
            raise PurgeJournalError()
    if provider.runtime_context.snapshot() != (state, revision):
        raise PurgeJournalError()
    return binding


def compose_purge_service(
    registry: PersonalContextPurgeRegistry,
    *,
    canonical_db_path: str | Path,
    server_service: ServerSyncService,
    runtime: LocalFirstSyncService,
    require_current: Callable[[], None],
) -> PersonalContextPurgeService | PersonalContextPurgeResult:
    """Compose explicit recovery only, retaining the original control owners."""

    require_current()
    journal = discover_purge_journal(registry, canonical_db_path=canonical_db_path)
    if journal is not None and journal.phase == "acknowledged":
        require_current()
        return local_purge_status(journal)
    if (
        not isinstance(server_service, ServerSyncService)
        or not isinstance(runtime, LocalFirstSyncService)
        or server_service.state_repository is not registry.state_repository
        or runtime.state_repository is not registry.state_repository
    ):
        raise PurgeJournalError()
    binding = (
        journal.receipt.binding
        if journal is not None
        else _live_purge_binding(
            registry,
            canonical_db_path=canonical_db_path,
            server_service=server_service,
        )
    )
    peer = server_service._capture_purge_peer(binding)
    peer_sources = server_service._purge_peer_sources()
    if journal is None and server_service._capture_purge_context(binding)[:4] != peer:
        raise PurgeJournalError()
    require_current()
    canonical_keys, interview_keys, custodians = build_purge_custodians()
    verifier = PurgeJournalVerifier(
        lifecycle=registry.lifecycle, receipt_protector=registry.receipt_protector
    )
    canonical = PersonalContextService.for_server_purge(
        owner=binding.owner,
        lifecycle=registry.lifecycle,
        journal_verifier=verifier,
    )
    drafts = InterviewDraftRepository.for_server_purge(
        Path(binding.owner.canonical_db_path).with_name(
            "tldw_chatbook_personal_context_interviews.db"
        ),
        key_protector=interview_keys,
        owner=binding.owner,
        lifecycle=registry.lifecycle,
        journal_verifier=verifier,
    )
    service = PersonalContextPurgeService(
        canonical=canonical,
        interviews=drafts,
        canonical_key_protector=canonical_keys,
        link_key_custodians=custodians,
        runtime=runtime,
        server_service=server_service,
        state_repository=registry.state_repository,
        lifecycle=registry.lifecycle,
        journal_verifier=verifier,
        receipt_protector=registry.receipt_protector,
        binding=binding,
        peer=peer,
        peer_sources=peer_sources,
        require_current=require_current,
    )
    require_current()
    final_peer = (
        server_service._capture_purge_peer(binding)
        if journal is not None
        else server_service._capture_purge_context(binding)[:4]
    )
    require_current()
    if final_peer != peer:
        raise PurgeJournalError()
    server_service._require_purge_peer_sources(peer, peer_sources)
    return service
