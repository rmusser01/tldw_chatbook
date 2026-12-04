"""Receive-only purge recovery through original authenticated owner boundaries."""

from __future__ import annotations

import asyncio
import contextvars
import hmac
import sqlite3
from collections.abc import Callable
from dataclasses import asdict, replace
from datetime import UTC, datetime

from tldw_chatbook.Sync_Interop.local_first_sync_service import LocalFirstSyncService
from tldw_chatbook.Sync_Interop.personal_context_adapter import (
    PersonalContextSyncAdapter,
)
from tldw_chatbook.Sync_Interop.personal_context_dispatcher import (
    PersonalContextOutboxDispatcher,
)
from tldw_chatbook.Sync_Interop.server_sync_service import ServerSyncService
from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository
from tldw_chatbook.tldw_api import (
    APIConnectionError,
    PersonalContextPurgePullResponse,
    TLDWAPIError,
)
from tldw_chatbook.runtime_policy.server_context import ServerContextError

from .interview_draft_repository import InterviewDraftRepository
from .key_protector import (
    KeyringProfileKeyProtector,
    ProfileKeyProtector,
    ProfileLockedError,
    canonical_key_protector_id,
)
from .lifecycle import PersonalContextLifecycle, PersonalContextLifecycleBusy
from .link_key_custody import (
    PersonalContextLinkKeyCustodian,
    delete_purge_link_key,
    link_key_custodian_id,
    link_key_reference,
)
from .link_service import PersonalContextLinkService
from .purge_inventory import complete_purge_inventory
from .purge_journal import (
    PurgeJournalError,
    PurgeJournalVerifier,
    PurgeReceiptProtector,
)
from .purge_models import (
    PURGE_JOURNAL_PHASES,
    PersonalContextPurgeBinding,
    PersonalContextPurgeJournal,
    PersonalContextPurgeReceipt,
    PersonalContextPurgeResult,
    canonical_key_reference_matches,
)
from .repository import PersonalContextRepository
from .service import PersonalContextService


class PersonalContextPurgeService:
    """Compose explicitly requested receive/recovery, never ordinary Sync.

    All owners are already composed control-only collaborators. Construction
    does not bootstrap a profile, open a client or activate key custody. The
    durable installation fence and independent receipt custody survive ACK.
    """

    def __init__(
        self,
        *,
        canonical: PersonalContextService,
        interviews: InterviewDraftRepository,
        canonical_key_protector: ProfileKeyProtector | None,
        link_key_custodians: tuple[PersonalContextLinkKeyCustodian, ...],
        runtime: LocalFirstSyncService,
        server_service: ServerSyncService,
        state_repository: SyncStateRepository,
        lifecycle: PersonalContextLifecycle,
        journal_verifier: PurgeJournalVerifier,
        receipt_protector: PurgeReceiptProtector,
        binding: PersonalContextPurgeBinding,
        peer: tuple | None = None,
        peer_sources: tuple | None = None,
        require_current: Callable[[], None] | None = None,
    ) -> None:
        if (
            not isinstance(canonical, PersonalContextService)
            or not isinstance(canonical._repository, PersonalContextRepository)
            or not isinstance(interviews, InterviewDraftRepository)
            or not isinstance(runtime, LocalFirstSyncService)
            or not isinstance(server_service, ServerSyncService)
            or not isinstance(state_repository, SyncStateRepository)
            or not state_repository.is_durable
            or not isinstance(lifecycle, PersonalContextLifecycle)
            or not isinstance(journal_verifier, PurgeJournalVerifier)
            or not isinstance(receipt_protector, PurgeReceiptProtector)
            or not isinstance(binding, PersonalContextPurgeBinding)
            or type(link_key_custodians) is not tuple
            or len(link_key_custodians) > 512
        ):
            raise PurgeJournalError()
        repository = canonical._repository
        if (
            not repository._purge_recovery_only
            or not interviews._purge_recovery_only
            or repository._owner != binding.owner
            or interviews._owner != binding.owner
            or repository._lifecycle is not lifecycle
            or interviews._lifecycle is not lifecycle
            or repository._purge_verifier is not journal_verifier
            or interviews._purge_verifier is not journal_verifier
            or lifecycle.state_repository is not state_repository
            or journal_verifier._lifecycle is not lifecycle
            or journal_verifier._protector is not receipt_protector
            or state_repository._require_purge_custody() is not receipt_protector
            or server_service.state_repository is not state_repository
            or runtime.state_repository is not state_repository
        ):
            raise PurgeJournalError()
        self._canonical = canonical
        self._interviews = interviews
        self._canonical_keys = canonical_key_protector
        self._custodians = link_key_custodians
        self._runtime = runtime
        self._server = server_service
        self._state = state_repository
        self._lifecycle = lifecycle
        self._verifier = journal_verifier
        self._protector = receipt_protector
        self._binding = binding
        self._peer = peer
        self._require_current = require_current
        self._peer_sources = (
            peer_sources
            if peer_sources is not None
            else (server_service._purge_peer_sources() if peer is not None else None)
        )
        self._sources = self._source_objects()
        self._owned_sources = (
            repository,
            interviews._protector,
            server_service.client_provider,
            getattr(server_service.client_provider, "runtime_context", None),
        )

    def _source_objects(self) -> tuple:
        return (
            self._canonical,
            self._interviews,
            self._canonical_keys,
            self._custodians,
            self._runtime,
            self._server,
            self._state,
            self._lifecycle,
            self._verifier,
            self._protector,
            self._binding,
            self._peer,
            self._peer_sources,
            self._require_current,
        )

    def _require_sources(self) -> None:
        if self._require_current is not None:
            self._require_current()
        if any(
            current is not original
            for current, original in zip(
                self._source_objects(), self._sources, strict=True
            )
        ):
            raise PurgeJournalError()
        repository, draft_protector, provider, runtime_context = self._owned_sources
        if (
            self._canonical._repository is not repository
            or self._interviews._protector is not draft_protector
            or repository._lifecycle is not self._lifecycle
            or repository._purge_verifier is not self._verifier
            or self._interviews._lifecycle is not self._lifecycle
            or self._interviews._purge_verifier is not self._verifier
            or self._lifecycle.state_repository is not self._state
            or self._verifier._lifecycle is not self._lifecycle
            or self._verifier._protector is not self._protector
            or self._state._require_purge_custody() is not self._protector
            or self._server.state_repository is not self._state
            or self._runtime.state_repository is not self._state
            or self._server.client_provider is not provider
            or getattr(provider, "runtime_context", None) is not runtime_context
        ):
            raise PurgeJournalError()

    def _require_peer(self, peer: tuple, *, live_link: bool = False) -> None:
        self._require_sources()
        if self._server._capture_purge_peer(self._binding, expected_peer=peer) != peer:
            raise PurgeJournalError()
        if live_link:
            self._server._capture_purge_context(self._binding, expected_peer=peer)
        self._require_revision(peer)

    def _action_peer(self) -> tuple:
        """Retain factory authentication; direct callers capture their own action."""
        peer = self._peer or self._server._capture_purge_peer(self._binding)
        self._require_peer(peer)
        return peer

    async def _check_peer(self, peer: tuple, *, live_link: bool = False) -> None:
        """Resolve original authentication off-loop, then apply a pure veto."""
        await self._local(lambda: self._require_peer(peer, live_link=live_link))
        self._require_revision(peer)

    async def _local[Result](self, operation: Callable[[], Result]) -> Result:
        def invoke() -> Result:
            self._require_sources()
            return operation()

        work = asyncio.get_running_loop().run_in_executor(
            None, contextvars.copy_context().run, invoke
        )
        cancellation = None
        while not work.done():
            try:
                await asyncio.shield(work)
            except asyncio.CancelledError as error:
                cancellation = cancellation or error
            except Exception:  # noqa: BLE001 - settled original error propagates below
                break
        if cancellation is not None:
            work.exception()
            raise cancellation
        value = work.result()
        self._require_sources()
        return value

    def _discover(self) -> PersonalContextPurgeJournal | None:
        self._require_sources()
        with self._lifecycle.mutation(self._binding.owner):
            records = self._lifecycle.committed_records(self._binding.owner)
            journals = tuple(
                self._protector.open(record.sealed_journal, binding=record.binding)
                for record in records
            )
            if not journals:
                return None
            matched = next(
                (value for value in journals if value.receipt.binding == self._binding),
                None,
            )
            if matched is None:
                raise PurgeJournalError()
            return self._verifier.require_committed(
                matched.receipt,
                allowed_phases=PURGE_JOURNAL_PHASES,
                require_inventory=False,
            )

    @staticmethod
    def _status(
        journal: PersonalContextPurgeJournal | None,
    ) -> PersonalContextPurgeResult:
        if journal is None:
            return PersonalContextPurgeResult("no_barrier")
        return PersonalContextPurgeResult(
            "acknowledged" if journal.phase == "acknowledged" else "retry_required",
            journal.receipt.purge_generation,
        )

    @staticmethod
    def _failure(error: Exception) -> PersonalContextPurgeResult:
        if isinstance(
            error,
            (PersonalContextLifecycleBusy, APIConnectionError, OSError, sqlite3.Error),
        ):
            return PersonalContextPurgeResult(
                "retry_required", reason="personal_context_purge_retry"
            )
        if isinstance(error, TLDWAPIError):
            return PersonalContextPurgeResult(
                "retry_required", reason="personal_context_purge_transport"
            )
        return PersonalContextPurgeResult(
            "attention_required", reason="personal_context_purge_proof_required"
        )

    def recover_local_fence(self) -> PersonalContextPurgeResult:
        """Authenticate existing installation fences without network or erasure."""
        try:
            return self._status(self._discover())
        except (
            ProfileLockedError,
            ServerContextError,
            OSError,
            sqlite3.Error,
            ValueError,
        ) as error:
            return self._failure(error)

    def check_local_integrity(self) -> PersonalContextPurgeResult:
        """Offer Check only after existing exact link integrity custody loads.

        Pending and terminal receipt proof stays independent of old content keys.
        Call from a finite worker; no HTTP, key creation or bootstrap occurs.
        """

        try:
            journal = self._discover()
            if journal is not None:
                return self._status(journal)
            peer = self._action_peer()
            self._integrity_adapter(peer)
            self._require_peer(peer, live_link=True)
            return PersonalContextPurgeResult("no_barrier")
        except (
            ProfileLockedError,
            ServerContextError,
            OSError,
            sqlite3.Error,
            ValueError,
        ) as error:
            return self._failure(error)

    def _integrity_adapter(self, peer: tuple) -> PersonalContextSyncAdapter:
        with self._lifecycle.mutation(self._binding.owner):
            self._require_peer(peer, live_link=True)
            self._lifecycle.assert_admissible(self._binding.owner)
            targets = self._state.list_personal_context_link_custody()
            target = next(
                (
                    value
                    for value in targets
                    if (
                        value.binding == self._binding
                        and value.owner_kind == "link_integrity"
                    )
                ),
                None,
            )
            if target is None:
                raise PurgeJournalError()
            custodians = {
                link_key_custodian_id(value): value for value in self._custodians
            }
            custodian = custodians.get(target.key_protector_id)
            if custodian is None:
                raise PurgeJournalError()
            return PersonalContextSyncAdapter(
                integrity_key=custodian.load(
                    **PersonalContextLinkService._key_binding(asdict(self._binding))
                ),
                integrity_key_id=self._binding.integrity_key_id,
            )

    def _admit(self, envelope, peer: tuple) -> PersonalContextPurgeJournal:
        with self._lifecycle.mutation(self._binding.owner):
            receipt = self._integrity_adapter(peer).validate_purge_barrier(
                envelope, binding=self._binding
            )
            journal = PersonalContextPurgeJournal(
                receipt, applied_at=datetime.now(UTC).isoformat()
            )
            sealed = self._protector.seal(journal, create=True)
            self._require_peer(peer, live_link=True)
            self._state.begin_personal_context_purge(
                receipt,
                sealed_journal=sealed,
                admission_guard=lambda: self._require_revision(peer),
            )
            return self._verifier.require_committed(
                receipt, allowed_phases=("received",), require_inventory=False
            )

    def _require_revision(self, peer: tuple) -> None:
        """Pure write-admission veto; never resolve credentials or touch SQL."""
        self._require_sources()
        runtime_context = self._owned_sources[3]
        if runtime_context.snapshot() != peer[1:3]:
            raise PurgeJournalError()
        if self._peer_sources is not None:
            self._server._require_purge_peer_sources(peer, self._peer_sources)

    def _cleanup(
        self, receipt: PersonalContextPurgeReceipt, peer: tuple
    ) -> PersonalContextPurgeJournal:
        with self._lifecycle.mutation(self._binding.owner):
            self._require_peer(peer)
            return cleanup_committed_purge(
                receipt,
                canonical=self._canonical,
                interviews=self._interviews,
                canonical_key_protector=self._canonical_keys,
                link_key_custodians=self._custodians,
                runtime=self._runtime,
            )

    def _publish_ack(self, receipt: PersonalContextPurgeReceipt, peer: tuple) -> None:
        with self._lifecycle.mutation(self._binding.owner):
            self._require_peer(peer)
            journal = self._verifier.require_committed(
                receipt, allowed_phases=("keys_removed", "acknowledged")
            )
            if journal.phase == "acknowledged":
                return
            sealed = self._protector.seal(replace(journal, phase="acknowledged"))
            self._require_peer(peer)
            self._state.advance_personal_context_purge(
                receipt=receipt,
                expected_phase="keys_removed",
                phase="acknowledged",
                sealed_journal=sealed,
                admission_guard=lambda: self._require_revision(peer),
            )
            self._verifier.require_committed(receipt, allowed_phases=("acknowledged",))

    async def _resume(
        self, journal: PersonalContextPurgeJournal, peer: tuple
    ) -> PersonalContextPurgeResult:
        if journal.phase == "acknowledged":
            return self._status(journal)
        cleaned = await self._local(lambda: self._cleanup(journal.receipt, peer))
        await self._check_peer(peer)
        if cleaned.phase == "acknowledged":
            return self._status(cleaned)
        await self._server.acknowledge_committed_personal_context_purge(
            receipt=journal.receipt,
            journal_verifier=self._verifier,
            expected_peer=peer,
            require_current=lambda: self._require_revision(peer),
        )
        await self._check_peer(peer)
        await self._local(lambda: self._publish_ack(journal.receipt, peer))
        await self._check_peer(peer)
        return PersonalContextPurgeResult(
            "acknowledged", journal.receipt.purge_generation
        )

    async def resume(self) -> PersonalContextPurgeResult:
        """Finish the original committed saga; never refetch or recreate keys."""
        try:
            journal = await self._local(self._discover)
            if journal is None or journal.phase == "acknowledged":
                return self._status(journal)
            peer = await self._local(self._action_peer)
            self._require_revision(peer)
            return await self._resume(journal, peer)
        except (
            ProfileLockedError,
            ServerContextError,
            OSError,
            sqlite3.Error,
            ValueError,
            TLDWAPIError,
        ) as error:
            return self._failure(error)

    async def check_server_deletion(self) -> PersonalContextPurgeResult:
        """Receive bounded purge-only controls under exact current home authority."""
        try:
            journal = await self._local(self._discover)
            if journal is not None and journal.phase == "acknowledged":
                return self._status(journal)
            peer = await self._local(self._action_peer)
            self._require_revision(peer)
            if journal is not None:
                return await self._resume(journal, peer)
            await self._local(lambda: self._integrity_adapter(peer))
            await self._check_peer(peer, live_link=True)
            cursor = None
            seen = set()
            barrier = None
            for _page in range(4):
                raw = await self._server._pull_v2_personal_context_purge(
                    binding=self._binding,
                    cursor=cursor,
                    expected_peer=peer,
                    require_current=lambda: self._require_revision(peer),
                )
                await self._check_peer(peer, live_link=True)
                page = PersonalContextPurgePullResponse.model_validate(raw)
                for envelope in page.envelopes:
                    if barrier is not None and envelope != barrier:
                        raise PurgeJournalError()
                    barrier = envelope
                if not page.has_more:
                    if barrier is None:
                        return PersonalContextPurgeResult("no_barrier")
                    journal = await self._local(
                        lambda envelope=barrier: self._admit(envelope, peer)
                    )
                    await self._check_peer(peer)
                    return await self._resume(journal, peer)
                if (
                    not page.envelopes
                    or page.next_cursor is None
                    or page.next_cursor == cursor
                    or page.next_cursor in seen
                ):
                    break
                cursor = page.next_cursor
                seen.add(cursor)
            return PersonalContextPurgeResult(
                "retry_required", reason="personal_context_purge_page_incomplete"
            )
        except (
            ProfileLockedError,
            ServerContextError,
            OSError,
            sqlite3.Error,
            ValueError,
            TLDWAPIError,
        ) as error:
            return self._failure(error)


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
            repository.verify_server_purge_key_custody(
                journal=journal, key_protector=canonical_key_protector
            )
            custodians = {
                link_key_custodian_id(value): value for value in link_key_custodians
            }
            for target in journal.custody_targets:
                if target.owner_kind == "canonical":
                    if (
                        not canonical_key_reference_matches(
                            receipt.binding.owner, target.key_reference, canonical_id
                        )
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
