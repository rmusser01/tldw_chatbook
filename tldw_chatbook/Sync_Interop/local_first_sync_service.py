"""Local-first Sync v2 orchestration for Chatbook."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Callable, Iterable, Mapping, Sequence, TYPE_CHECKING

from loguru import logger

from tldw_chatbook.Backup_Recovery.runtime_producer_lifetime import (
    ProducerLifetime,
)
from tldw_chatbook.Sync_Interop.envelope_applier import SyncEnvelopeApplier
from tldw_chatbook.Sync_Interop.sync_state import NOTES_ORGANIZATION_DOMAINS
from tldw_chatbook.Sync_Interop.sync_state import is_local_first_sync_profile_mode
from tldw_chatbook.Sync_Interop.validation import (
    validate_outgoing_envelope_scope,
    validate_pull_pagination_state,
    validate_pulled_response_scope,
    validate_push_response_scope,
)

from .server_sync_service import _sync_call

if TYPE_CHECKING:
    from tldw_chatbook.Notes.notes_organization_repository import (
        NotesOrganizationRepository,
    )
    from tldw_chatbook.tldw_api import SyncV2Envelope

#: The Sync v2 domains that carry a note's title and text (TASK-34000.29,
#: final review C-1): the coarse ``notes`` domain and the per-note
#: ``notes.note`` domain. An upsert in either is held back once the note has
#: been deleted for good.
NOTE_CONTENT_DOMAINS = frozenset({"notes", "notes.note"})
#: The operations that may still leave the device for a purged note: they
#: carry no content, and a pending server-side delete must still propagate.
NOTE_TOMBSTONE_OPERATIONS = frozenset({"delete", "tombstone"})


class LocalFirstSyncService:
    """Push local envelopes, pull remote envelopes, and apply them locally."""

    def _maintenance_close_admission(self):
        """Fence new calls before lower storage admission closes."""
        self._producer_lifetime.close()

    async def _maintenance_drain(self, deadline):
        """Wait for accepted calls without cancelling their native work."""
        return await self._producer_lifetime.drain(deadline)

    def _maintenance_resume(self):
        """Reopen only after accepted work and ordinary storage have settled."""
        self._producer_lifetime.resume()

    def __init__(
        self,
        *,
        server_service: Any,
        state_repository: Any,
        local_store: Any,
        dataset_keys: dict[str, bytes] | None = None,
        notes_organization_repository: NotesOrganizationRepository | None = None,
        notes_organization_sync_service: Any | None = None,
        personal_context_outbox_dispatcher: Any = None,
        personal_context_service: Any = None,
        personal_context_runtime_loader: Any = None,
        note_exists: Callable[[Iterable[str]], Iterable[str]] | None = None,
        notes_mirror: Any = None,
        notes_mirror_scope: tuple[str, str | None, str | None] | None = None,
    ) -> None:
        self._producer_lifetime = ProducerLifetime()
        self.notes_mirror = notes_mirror
        self.notes_mirror_scope = notes_mirror_scope
        self.server_service = server_service
        self.state_repository = state_repository
        self.local_store = local_store
        self.dataset_keys = dataset_keys if dataset_keys is not None else {}
        self.notes_organization_repository = notes_organization_repository
        self.notes_organization_sync_service = notes_organization_sync_service
        self.personal_context_outbox_dispatcher = personal_context_outbox_dispatcher
        self.personal_context_service = personal_context_service
        self.personal_context_runtime_loader = personal_context_runtime_loader
        #: TASK-34000.29 (final review C-1): which of a batch's note ids still
        #: have a ``notes`` row, deleted or not -- wired from the ChaChaNotes
        #: database (``CharactersRAGDB.note_ids_present``), never from
        #: ``local_store`` (the in-memory P2 protocol). One batched lookup per
        #: push; a note deleted for good has no row, so its queued upsert is
        #: never pushed, whatever became of the purge-time outbox discard.
        self.note_exists = note_exists

    def _held_note_ids(self, note_ids: Iterable[str]) -> tuple[set[str], set[str]]:
        """``(held, purged)`` for the note ids a push batch carries content for.

        ``purged`` are the ids with no ``notes`` row: held back and healed.
        ``held`` is ``purged``, or EVERY id when the lookup raised -- that
        fails closed (held this cycle, not healed, retried next time),
        because a deleted note's words must never leave the device on a
        guess. With no seam injected (a device without a Notes database has
        no purge to guard) nothing is held.
        """
        ids = sorted({str(note_id) for note_id in note_ids if str(note_id or "")})
        if not ids or self.note_exists is None:
            return set(), set()
        try:
            present = {str(note_id) for note_id in self.note_exists(ids)}
        except Exception as error:  # noqa: BLE001 - one normalized boundary
            logger.warning(
                "Sync v2 push could not check its note envelopes against the "
                "notes database; holding them back this cycle: {}",
                type(error).__name__,
            )
            return set(ids), set()
        purged = {note_id for note_id in ids if note_id not in present}
        return purged, purged

    @staticmethod
    def _note_content_envelope_id(
        domain: Any, operation: Any, object_id: Any
    ) -> str | None:
        """The note id an envelope would push content for, or ``None``."""
        if str(domain) not in NOTE_CONTENT_DOMAINS:
            return None
        if str(operation) in NOTE_TOMBSTONE_OPERATIONS:
            return None
        note_id = str(object_id or "")
        return note_id or None

    @classmethod
    def _purge_guarded_note_id(
        cls, domain: Any, operation: Any, object_id: Any, payload: Any
    ) -> str | None:
        """The note an envelope pushes content or a link for, or ``None``.

        Content: a ``notes`` / ``notes.note`` upsert (final review C-1).
        Link (PR #3423 Qodo 2): a ``notes.folder_link`` upsert's ``note_id``,
        or a note-subject ``notes.keyword_link`` upsert's ``subject_id`` --
        a link to a note deleted for good would reach the server without the
        note. Tombstones are never held, for content or links.
        """
        note_id = cls._note_content_envelope_id(domain, operation, object_id)
        if note_id is not None:
            return note_id
        if str(operation) != "upsert" or not isinstance(payload, Mapping):
            return None
        if str(domain) == "notes.folder_link":
            subject = payload.get("note_id")
        elif str(domain) != "notes.keyword_link":
            return None
        elif payload.get("subject_type") == "note":
            subject = payload.get("subject_id")
        else:
            return None
        return str(subject or "") or None

    @staticmethod
    def _guarded_payload(payload: Any, payload_clear: Any) -> Mapping[str, Any] | None:
        """The payload the purge guard reads: ``payload`` when it is a
        non-empty object, else ``payload_clear`` when it is one.

        PR #3423 re-review 3 (m-3): the same rule, spelled in SQL, is the one
        the heal deletes by (``SyncStateRepository._GUARDED_PAYLOAD_PATH_SQL``),
        so a link this guard holds back is one the heal can drop -- never
        held on every push for ever.
        """
        if isinstance(payload, Mapping) and payload:
            return payload
        return payload_clear if isinstance(payload_clear, Mapping) else None

    def _drop_purged_note_outbox_entries(
        self, outbox_entries: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Skip, and heal, every queued upsert for a note deleted for good.

        TASK-34000.29 (final review C-1). The purge-time discard
        (``NotesScopeService._discard_purged_note_sync_history``) runs after
        the purge commits and may fail or never run (the app quit between
        the two), so the outbox can still hold the note's title and text.
        This is the one place content leaves the device: a ``notes`` or
        ``notes.note`` upsert whose note has no row is not pushed, and its
        history is dropped through ``discard_sync_v2_note_history`` (inside
        a logged try, so a failed heal retries next cycle instead of
        pushing). Delete and tombstone envelopes still go out, and a note in
        Recently deleted still has its row, so its upsert may go.

        PR #3423 Qodo 2: a folder or keyword LINK upsert for such a note is
        held and healed the same way (``_purge_guarded_note_id``). The
        organization drain can copy a link after the purge's own outbox
        discard -- it reads its pending intents, the purge commits and
        discards, then the drain inserts -- and that discard may fail or
        never run.
        """
        def content_note_id(entry: Mapping[str, Any]) -> str | None:
            envelope = entry.get("envelope") or {}
            return self._purge_guarded_note_id(
                entry.get("domain", envelope.get("domain")),
                envelope.get("operation"),
                envelope.get("object_id"),
                self._guarded_payload(
                    envelope.get("payload"), envelope.get("payload_clear")
                ),
            )

        candidates = {
            note_id
            for entry in outbox_entries
            if (note_id := content_note_id(entry)) is not None
        }
        if not candidates:
            return outbox_entries
        held, purged = self._held_note_ids(candidates)
        if not held:
            return outbox_entries
        kept = [entry for entry in outbox_entries if content_note_id(entry) not in held]
        for note_id in sorted(purged):
            try:
                self.state_repository.discard_sync_v2_note_history(note_id)
            except Exception as error:  # noqa: BLE001 - the skip already held
                logger.warning(
                    "Sync v2 push skipped a purged note's queued upsert but could "
                    "not drop it from the outbox; it is skipped again next cycle: {}",
                    type(error).__name__,
                )
        return kept

    def _drop_purged_note_outgoing(self, outgoing_parsed: list[Any]) -> list[Any]:
        """Skip an unsaved upsert for a note deleted for good (no outbox row)."""

        def content_note_id(envelope: Any) -> str | None:
            return self._purge_guarded_note_id(
                envelope.domain,
                envelope.operation,
                envelope.object_id,
                self._guarded_payload(
                    getattr(envelope, "payload", None),
                    getattr(envelope, "payload_clear", None),
                ),
            )

        candidates = {
            note_id
            for envelope in outgoing_parsed
            if (note_id := content_note_id(envelope)) is not None
        }
        if not candidates:
            return outgoing_parsed
        held, _purged = self._held_note_ids(candidates)
        if not held:
            return outgoing_parsed
        return [
            envelope
            for envelope in outgoing_parsed
            if content_note_id(envelope) not in held
        ]

    @_sync_call(delegate=True, local=True)
    async def sync_once(
        self,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None = None,
        workspace_scope: str | None = None,
        domains: list[str],
        outgoing_envelopes: list[SyncV2Envelope | Mapping[str, Any]] | None = None,
        page_size: int | None = None,
        dataset_key: bytes | None = None,
    ) -> dict[str, Any]:
        """Run one local-first Sync v2 push, pull, and apply cycle.

        Args:
            server_profile_id: Stable identifier for the configured server profile.
            authenticated_principal_id: Optional user or account identity for scoped state.
            workspace_scope: Optional workspace identifier for workspace-scoped datasets.
            domains: Sync v2 domains to include in this cycle.
            outgoing_envelopes: Additional unsaved envelopes to push with the durable outbox.
            page_size: Optional pull page size to request from the server.
            dataset_key: Optional dataset key override for decrypting pulled envelopes.

        Returns:
            Summary containing pushed, pulled, applied, conflict, cursor, and outbox counts.

        Raises:
            ValueError: If profile state, dataset identity, encryption key, or transport
                validation is invalid.
            Exception: Propagates server transport and local apply failures after recording
                sync state.
        """
        # Deferred import: avoid module-scope tldw_api schema import (task-285 phase 2).
        from tldw_chatbook.tldw_api import SyncV2Envelope
        from tldw_chatbook.tldw_api.exceptions import (
            APIConnectionError,
            APIResponseError,
            AuthenticationError,
        )

        profile = self.state_repository.get_sync_v2_profile_state(
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
        )
        if profile is None:
            raise ValueError("local_first Sync v2 profile is required")
        if not is_local_first_sync_profile_mode(profile.get("profile_mode")):
            raise ValueError("sync_once requires a local_first Sync v2 profile")

        dataset_id = profile.get("dataset_id")
        device_id = profile.get("device_id")
        if not dataset_id or not device_id:
            raise ValueError(
                "local_first Sync v2 profile requires device_id and dataset_id"
            )

        if "notes.note" in domains and (
            self.notes_mirror is None
            or self.notes_mirror_scope
            != (server_profile_id, authenticated_principal_id, workspace_scope)
        ):
            raise ValueError("notes_mirror_scope_unavailable")
        notes_authority = None
        if any(domain in {"notes", "notes.note"} for domain in domains):
            capture = getattr(self.server_service, "capture_notes_authority", None)
            try:
                if not callable(capture):
                    raise TypeError("notes_authority_unavailable")
                notes_authority = await capture(
                    server_profile_id,
                    authenticated_principal_id=authenticated_principal_id,
                    workspace_scope=workspace_scope,
                    dataset_id=str(dataset_id),
                    device_id=str(device_id),
                )
                if (
                    not isinstance(notes_authority, tuple)
                    or len(notes_authority) != 2
                    or notes_authority[0] is None
                    or not callable(notes_authority[1])
                ):
                    raise TypeError("notes_authority_unavailable")
                notes_authority[1]()
            except (
                TypeError,
                ValueError,
                APIConnectionError,
                APIResponseError,
                AuthenticationError,
            ) as exc:
                reason = (
                    str(exc)
                    if str(exc)
                    in {"notes_authority_unavailable", "notes_authority_changed"}
                    else "notes_authority_unavailable"
                )
                self._persist_profile_state(
                    profile=profile,
                    dataset_cursors=dict(profile.get("dataset_cursors") or {}),
                    last_error=reason,
                )
                raise ValueError(reason) from exc
            if profile.get("last_error") in {
                "notes_authority_unavailable",
                "notes_authority_changed",
            }:
                profile = {**profile, "last_error": None}
        authority_fields = (
            {"notes_authority": notes_authority} if notes_authority is not None else {}
        )

        uses_personal_context = any(
            domain.startswith("personal_context.") for domain in domains
        )
        if uses_personal_context and (
            (
                dataset_key is None
                and self.dataset_keys.get(str(dataset_id)) is None
            )
            or self.personal_context_outbox_dispatcher is None
            or self.personal_context_service is None
        ) and callable(self.personal_context_runtime_loader):
            self.personal_context_runtime_loader(
                server_profile_id=server_profile_id,
                authenticated_principal_id=authenticated_principal_id,
            )
        key = dataset_key or self.dataset_keys.get(str(dataset_id))
        organization_only = bool(domains) and all(
            domain in NOTES_ORGANIZATION_DOMAINS for domain in domains
        )
        if key is None and not organization_only:
            raise ValueError(
                "dataset key is required for local_first Sync v2 envelopes"
            )

        if self.notes_organization_sync_service is not None:
            self.notes_organization_sync_service.finalize_pending_note_organization_receipts(
                server_profile_id=server_profile_id,
                dataset_id=str(dataset_id),
            )
            if "notes" in domains:
                drained_notes = (
                    self.notes_organization_sync_service.drain_pending_note_intents(
                        server_profile_id=server_profile_id,
                        authenticated_principal_id=authenticated_principal_id,
                        workspace_scope=workspace_scope,
                    )
                )
                if drained_notes.get("blocked"):
                    raise ValueError(drained_notes["reason"])
                profile = (
                    self.state_repository.get_sync_v2_profile_state(
                        server_profile_id=server_profile_id,
                        authenticated_principal_id=authenticated_principal_id,
                        workspace_scope=workspace_scope,
                    )
                    or profile
                )
        if self.notes_organization_sync_service is not None and any(
            domain in NOTES_ORGANIZATION_DOMAINS for domain in domains
        ):
            self.notes_organization_sync_service.drain_pending_intents(
                server_profile_id=server_profile_id,
                authenticated_principal_id=authenticated_principal_id,
                workspace_scope=workspace_scope,
                dataset_id=str(dataset_id),
                device_id=str(device_id),
            )
        if uses_personal_context and (
            self.personal_context_outbox_dispatcher is None
            or self.personal_context_service is None
        ):
            raise ValueError("personal_context_sync_transport_unavailable")
        personal_context_link = None
        if uses_personal_context:
            personal_context_link = self.state_repository.get_personal_context_link_state(
                server_profile_id=server_profile_id,
                authenticated_principal_id=authenticated_principal_id,
            )
            if personal_context_link is None or not self.state_repository.personal_context_sync_enabled(
                server_profile_id=server_profile_id,
                authenticated_principal_id=authenticated_principal_id,
                dataset_id=str(dataset_id),
                device_id=str(device_id),
                profile_id=personal_context_link.get("profile_id"),
                integrity_key_id=personal_context_link.get("integrity_key_id"),
                key_record_id=personal_context_link.get("key_record_id"),
                purge_generation=personal_context_link.get("purge_generation"),
                confirmed_cursor=(profile.get("dataset_cursors") or {}).get("sync_v2"),
            ):
                raise ValueError("personal_context_link_incomplete")

        profile_outbox_result = {"dispatched": 0, "quarantined": 0}
        if uses_personal_context:
            assert self.personal_context_outbox_dispatcher is not None
            assert personal_context_link is not None
            profile_outbox_result = (
                self.personal_context_outbox_dispatcher.dispatch_pending(
                    server_profile_id=server_profile_id,
                    authenticated_principal_id=authenticated_principal_id,
                    workspace_scope=workspace_scope,
                    dataset_id=str(dataset_id),
                    device_id=str(device_id),
                    storage_key=key,
                    profile_id=str(personal_context_link["profile_id"]),
                    integrity_key_id=str(personal_context_link["integrity_key_id"]),
                    key_record_id=str(personal_context_link["key_record_id"]),
                    purge_generation=int(personal_context_link["purge_generation"]),
                    confirmed_cursor=str(personal_context_link["confirmed_cursor"]),
                )
            )

        cursor_record = self.state_repository.get_remote_pull_cursor(
            source_authority="server",
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
            domain="sync_v2",
            remote_collection=str(dataset_id),
        )

        outbox_entries = self.state_repository.list_pending_sync_v2_outbox_envelopes(
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
            dataset_id=str(dataset_id),
            domains=list(domains),
        )
        if self.notes_organization_sync_service is not None:
            notes_db = self.notes_organization_sync_service.notes_repository.db
            outbox_entries = [
                entry
                for entry in outbox_entries
                if str(entry.get("domain")) != "notes"
                or notes_db.is_note_dispatchable(
                    str(entry["envelope"].get("object_id") or "")
                )
            ]
        # Final review C-1: whatever the organization service, a purged
        # note's queued upsert never leaves the device (both Notes domains).
        outbox_entries = self._drop_purged_note_outbox_entries(outbox_entries)
        try:
            outbox_parsed = []
            for entry in outbox_entries:
                envelope = self._coerce_envelope(entry["envelope"])
                if envelope.domain.startswith("personal_context."):
                    assert self.personal_context_outbox_dispatcher is not None
                    envelope = self.personal_context_outbox_dispatcher.adapter.restore_from_storage(
                        envelope,
                        storage_key=key,
                    )
                outbox_parsed.append(envelope)
            outgoing_parsed = [
                self._coerce_envelope(envelope)
                for envelope in (outgoing_envelopes or [])
            ]
            if self.notes_organization_sync_service is not None:
                notes_db = self.notes_organization_sync_service.notes_repository.db
                outgoing_parsed = [
                    envelope
                    for envelope in outgoing_parsed
                    if envelope.domain != "notes"
                    or notes_db.is_note_dispatchable(str(envelope.object_id or ""))
                ]
            outgoing_parsed = self._drop_purged_note_outgoing(outgoing_parsed)
            validate_outgoing_envelope_scope(
                dataset_id=str(dataset_id),
                device_id=str(device_id),
                envelopes=[*outbox_parsed, *outgoing_parsed],
                domains=list(domains),
            )
        except Exception as exc:
            self._record_sync_error(profile=profile, stage="push", exc=exc)
            raise
        note_envelopes = [
            envelope
            for envelope in [*outbox_parsed, *outgoing_parsed]
            if envelope.domain in {"notes", "notes.note"}
        ]
        if note_envelopes:
            probe = getattr(self.server_service, "get_v2_capabilities", None)
            try:
                capabilities = (
                    self._dump(
                        await probe(dataset_id=str(dataset_id), **authority_fields)
                    )
                    if callable(probe)
                    else {}
                )
                writable = capabilities.get("writable_adapter_versions", {})
                unsafe = [
                    envelope
                    for envelope in note_envelopes
                    if (
                        envelope.domain == "notes"
                        and (
                            2 not in writable.get("notes", [])
                            or (
                                envelope.payload_ciphertext
                                and envelope.adapter_version != 2
                            )
                        )
                    )
                    or envelope.adapter_version not in writable.get(envelope.domain, [])
                ]
            except Exception as exc:
                self._record_outbox_push_failure(
                    server_profile_id=server_profile_id,
                    authenticated_principal_id=authenticated_principal_id,
                    workspace_scope=workspace_scope,
                    dataset_id=str(dataset_id),
                    outbox_entries=outbox_entries,
                    exc=exc,
                )
                self._record_sync_error(profile=profile, stage="capability", exc=exc)
                raise
            if unsafe:
                error = "notes_language_upgrade_required"
                self.state_repository.mark_sync_v2_outbox_push_results(
                    server_profile_id=server_profile_id,
                    authenticated_principal_id=authenticated_principal_id,
                    workspace_scope=workspace_scope,
                    dataset_id=str(dataset_id),
                    accepted=[],
                    conflicts=[],
                    rejected=[
                        {
                            "client_envelope_id": envelope.client_envelope_id,
                            "error_code": error,
                        }
                        for envelope in unsafe
                    ],
                )
                self._persist_profile_state(
                    profile=profile,
                    dataset_cursors=dict(profile.get("dataset_cursors") or {}),
                    last_error=error,
                )
                raise ValueError(error)

        outbox_payloads = [
            envelope.model_dump(mode="json") for envelope in outbox_parsed
        ]
        outgoing_payloads = [
            envelope.model_dump(mode="json") for envelope in outgoing_parsed
        ]
        push_items = [
            {"payload": payload, "outbox_entry": entry}
            for payload, entry in zip(outbox_payloads, outbox_entries)
        ]
        push_items.extend(
            {"payload": payload, "outbox_entry": None} for payload in outgoing_payloads
        )
        push_record: dict[str, Any] = {
            "dataset_id": str(dataset_id),
            "accepted": [],
            "rejected": [],
            "conflicts": [],
        }
        outbox_result = {"dispatched": 0, "retained": 0}
        if push_items:
            processed_outbox_ids: set[int] = set()
            push_cursor = cursor_record.cursor
            for batch_items in self._chunk_push_items(
                push_items,
                batch_size=self._max_push_batch_size(
                    profile.get("capabilities"),
                    fallback_size=len(push_items),
                ),
            ):
                batch_payloads = [item["payload"] for item in batch_items]
                try:
                    push = self.server_service.push_v2_envelopes
                    if uses_personal_context:
                        push = getattr(
                            self.server_service,
                            "_push_v2_personal_context_complete",
                            None,
                        )
                        if not callable(push):
                            raise ValueError(
                                "personal_context_sync_transport_unavailable"
                            )
                    batch_record = self._dump(
                        await push(
                            dataset_id=str(dataset_id),
                            device_id=str(device_id),
                            envelopes=batch_payloads,
                            domains=list(domains),
                            idempotency_key=self._push_idempotency_key(
                                dataset_id=str(dataset_id),
                                device_id=str(device_id),
                                cursor=push_cursor,
                                envelopes=batch_payloads,
                            ),
                            last_known_cursor=push_cursor,
                            **authority_fields,
                        )
                    )
                    batch_outbox_entries = [
                        item["outbox_entry"]
                        for item in batch_items
                        if item["outbox_entry"] is not None
                    ]
                except Exception as exc:
                    failed_outbox_entries = [
                        entry
                        for entry in outbox_entries
                        if int(entry["outbox_id"]) not in processed_outbox_ids
                    ]
                    if failed_outbox_entries:
                        self._record_outbox_push_failure(
                            server_profile_id=server_profile_id,
                            authenticated_principal_id=authenticated_principal_id,
                            workspace_scope=workspace_scope,
                            dataset_id=str(dataset_id),
                            outbox_entries=failed_outbox_entries,
                            exc=exc,
                        )
                    self._record_sync_error(profile=profile, stage="push", exc=exc)
                    raise

                try:
                    validate_push_response_scope(
                        dataset_id=str(dataset_id),
                        response_dataset_id=batch_record.get("dataset_id"),
                        submitted_client_envelope_ids=[
                            str(envelope["client_envelope_id"])
                            for envelope in batch_payloads
                        ],
                        accepted=batch_record.get("accepted", []),
                        rejected=batch_record.get("rejected", []),
                        conflicts=batch_record.get("conflicts", []),
                    )
                except Exception as exc:
                    self._record_sync_error(profile=profile, stage="push", exc=exc)
                    raise

                if notes_authority is not None:
                    notes_authority[1]()
                for result_key in ("accepted", "rejected", "conflicts"):
                    push_record[result_key].extend(batch_record.get(result_key, []))
                if batch_record.get("next_cursor") is not None:
                    push_cursor = batch_record.get("next_cursor")
                    push_record["next_cursor"] = push_cursor

                if batch_outbox_entries:
                    batch_result = (
                        self.state_repository.mark_sync_v2_outbox_push_results(
                            server_profile_id=server_profile_id,
                            authenticated_principal_id=authenticated_principal_id,
                            workspace_scope=workspace_scope,
                            dataset_id=str(dataset_id),
                            accepted=batch_record.get("accepted", []),
                            rejected=batch_record.get("rejected", []),
                            conflicts=batch_record.get("conflicts", []),
                        )
                    )
                    outbox_result["dispatched"] += batch_result["dispatched"]
                    outbox_result["retained"] += batch_result["retained"]
                    processed_outbox_ids.update(
                        int(entry["outbox_id"]) for entry in batch_outbox_entries
                    )

        if self.notes_organization_sync_service is not None:
            self.notes_organization_sync_service.reconcile_acknowledgements(
                server_profile_id=server_profile_id,
                authenticated_principal_id=authenticated_principal_id,
                workspace_scope=workspace_scope,
                dataset_id=str(dataset_id),
            )

        try:
            pull = self.server_service.pull_v2_envelopes
            if uses_personal_context:
                pull = getattr(
                    self.server_service,
                    "_pull_v2_personal_context_complete",
                    None,
                )
                if not callable(pull):
                    raise ValueError("personal_context_sync_transport_unavailable")
            pulled = self._dump(
                await pull(
                    dataset_id=str(dataset_id),
                    device_id=str(device_id),
                    cursor=cursor_record.cursor,
                    domains=list(domains),
                    page_size=page_size,
                    include_own_changes=False,
                    **authority_fields,
                )
            )
        except Exception as exc:
            self._record_sync_error(profile=profile, stage="pull", exc=exc)
            raise
        applier = SyncEnvelopeApplier(
            dataset_key=key,
            local_store=self.local_store,
            notes_mirror=self.notes_mirror,
            dataset_id=str(dataset_id),
            notes_organization_repository=self.notes_organization_repository,
            notes_organization_server_profile_id=server_profile_id,
            personal_context_adapter=(
                None
                if self.personal_context_outbox_dispatcher is None
                else self.personal_context_outbox_dispatcher.adapter
            ),
            personal_context_service=self.personal_context_service,
        )
        try:
            envelopes = [
                SyncV2Envelope.model_validate(envelope)
                for envelope in pulled.get("envelopes", [])
            ]
            validate_pulled_response_scope(
                dataset_id=str(dataset_id),
                response_dataset_id=pulled.get("dataset_id"),
                envelopes=envelopes,
                domains=list(domains),
                excluded_device_id=str(device_id),
            )
            validate_pull_pagination_state(
                has_more=pulled.get("has_more", False),
                next_cursor=pulled.get("next_cursor"),
                envelope_count=len(envelopes),
            )
            if notes_authority is not None:
                notes_authority[1]()
            results = [applier.apply(envelope) for envelope in envelopes]
            for envelope, result in zip(envelopes, results):
                if (
                    result.get("status") == "applied"
                    and envelope.domain.startswith("personal_context.")
                    and (envelope.server_cursor or envelope.server_sequence) is not None
                ):
                    server_cursor = envelope.server_cursor
                    if server_cursor is None:
                        server_cursor = envelope.server_sequence
                    assert server_cursor is not None
                    self.state_repository.record_sync_v2_remote_head(
                        server_profile_id=server_profile_id,
                        authenticated_principal_id=authenticated_principal_id,
                        workspace_scope=workspace_scope,
                        dataset_id=str(dataset_id),
                        domain=envelope.domain,
                        object_id=str(envelope.object_id),
                        server_cursor=int(server_cursor),
                        object_revision=envelope.object_revision,
                        payload_hash=envelope.payload_hash,
                    )
        except Exception as exc:
            self._record_sync_error(profile=profile, stage="apply", exc=exc)
            raise
        rejected_results = [
            result for result in results if result.get("status") == "rejected"
        ]
        if rejected_results:
            rejection_message = self._rejection_message(rejected_results)
            self._persist_profile_state(
                profile=profile,
                dataset_cursors=dict(profile.get("dataset_cursors") or {}),
                last_error=f"apply_rejected: {rejection_message}",
            )
            raise ValueError(f"apply rejected: {rejection_message}")
        next_cursor = (
            pulled.get("next_cursor")
            or push_record.get("next_cursor")
            or cursor_record.cursor
        )
        dataset_cursors = dict(profile.get("dataset_cursors") or {})
        if next_cursor is not None:
            dataset_cursors["sync_v2"] = next_cursor
            self.state_repository.set_remote_pull_cursor(
                source_authority="server",
                server_profile_id=server_profile_id,
                authenticated_principal_id=authenticated_principal_id,
                workspace_scope=workspace_scope,
                domain="sync_v2",
                remote_collection=str(dataset_id),
                cursor=next_cursor,
            )
        conflicts = [
            result["conflict"]
            for result in results
            if result.get("status") == "conflict" and "conflict" in result
        ]
        self._record_conflict_reviews(
            profile=profile,
            dataset_id=str(dataset_id),
            outbox_entries=outbox_entries,
            push_conflicts=push_record.get("conflicts", []),
            apply_conflicts=conflicts,
        )
        self._persist_profile_state(
            profile=profile,
            dataset_cursors=dataset_cursors,
            last_error=self._attention_status_message(push_record, conflicts),
        )

        return {
            "dataset_id": str(dataset_id),
            "device_id": str(device_id),
            "domains": list(domains),
            "pushed_envelopes": len(push_record.get("accepted", [])),
            "rejected_envelopes": push_record.get("rejected", []),
            "push_conflicts": push_record.get("conflicts", []),
            "outbox_drained": len(outbox_entries),
            "outbox_dispatched": outbox_result["dispatched"],
            "outbox_retained": outbox_result["retained"],
            "profile_outbox_dispatched": profile_outbox_result["dispatched"],
            "profile_outbox_quarantined": profile_outbox_result["quarantined"],
            "pulled_envelopes": len(pulled.get("envelopes", [])),
            "applied_envelopes": sum(
                1 for result in results if result.get("status") == "applied"
            ),
            "conflicts": conflicts,
            "next_cursor": next_cursor,
            "has_more": bool(pulled.get("has_more", False)),
            "results": results,
        }

    async def pull_notes_organization_history(
        self,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None,
        workspace_scope: str | None,
        page_size: int = 200,
        after_page: Any | None = None,
    ) -> dict[str, Any]:
        """Pull and apply bootstrap/history pages without opening a push path."""

        from tldw_chatbook.tldw_api import SyncV2Envelope

        if self.notes_organization_repository is None:
            raise ValueError("Notes organization repository is required")
        from tldw_chatbook.Notes.notes_organization_repository import (
            NotesOrganizationRepository,
        )

        organization_repository = NotesOrganizationRepository(
            self.notes_organization_repository.db,
            server_profile_id=server_profile_id,
        )
        profile = self.state_repository.get_sync_v2_profile_state(
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
        )
        if (
            profile is None
            or not profile.get("dataset_id")
            or not profile.get("device_id")
        ):
            raise ValueError("persisted Notes organization profile is required")
        dataset_id = str(profile["dataset_id"])
        device_id = str(profile["device_id"])
        cursor_record = self.state_repository.get_remote_pull_cursor(
            source_authority="server",
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
            domain="sync_v2",
            remote_collection=dataset_id,
        )
        cursor = cursor_record.cursor
        applied = 0
        conflicts: list[dict[str, Any]] = []
        while True:
            page = self._dump(
                await self.server_service.pull_v2_envelopes(
                    dataset_id=dataset_id,
                    device_id=device_id,
                    cursor=cursor,
                    domains=list(NOTES_ORGANIZATION_DOMAINS),
                    page_size=page_size,
                    include_own_changes=True,
                )
            )
            envelopes = [
                SyncV2Envelope.model_validate(value)
                for value in page.get("envelopes", [])
            ]
            validate_pulled_response_scope(
                dataset_id=dataset_id,
                response_dataset_id=page.get("dataset_id"),
                envelopes=envelopes,
                domains=list(NOTES_ORGANIZATION_DOMAINS),
            )
            validate_pull_pagination_state(
                has_more=page.get("has_more", False),
                next_cursor=page.get("next_cursor"),
                envelope_count=len(envelopes),
            )
            applier = SyncEnvelopeApplier(
                local_store=self.local_store,
                notes_organization_repository=organization_repository,
            )
            results = [
                {"status": "ignored", "reason": "keep_local"}
                if self._resolved_notes_adoption(
                    envelope, repository=organization_repository
                )
                == "keep_local"
                else applier.apply(envelope)
                for envelope in envelopes
            ]
            rejected_results = [
                result for result in results if result.get("status") == "rejected"
            ]
            if rejected_results:
                raise ValueError(
                    f"apply rejected: {self._rejection_message(rejected_results)}"
                )
            applied += sum(result.get("status") == "applied" for result in results)
            page_conflicts: list[dict[str, Any]] = []
            for result in results:
                conflict = result.get("conflict")
                if result.get("status") == "conflict" and isinstance(conflict, dict):
                    page_conflicts.append(conflict)
            conflicts.extend(page_conflicts)
            if page_conflicts:
                return {
                    "applied_envelopes": applied,
                    "conflicts": conflicts,
                    "next_cursor": cursor,
                    "has_more": True,
                }
            next_cursor = page.get("next_cursor")
            if next_cursor is not None:
                cursor = str(next_cursor)
                self.state_repository.set_remote_pull_cursor(
                    source_authority="server",
                    server_profile_id=server_profile_id,
                    authenticated_principal_id=authenticated_principal_id,
                    workspace_scope=workspace_scope,
                    domain="sync_v2",
                    remote_collection=dataset_id,
                    cursor=cursor,
                )
                dataset_cursors = dict(profile.get("dataset_cursors") or {})
                dataset_cursors["sync_v2"] = cursor
                self._persist_profile_state(
                    profile=profile,
                    dataset_cursors=dataset_cursors,
                    last_error=None,
                )
                profile = {**profile, "dataset_cursors": dataset_cursors}
            if after_page is not None:
                after_page(cursor)
            if not page.get("has_more"):
                return {
                    "applied_envelopes": applied,
                    "conflicts": conflicts,
                    "next_cursor": cursor,
                    "has_more": False,
                }

    def _resolved_notes_adoption(
        self, envelope: Any, *, repository: Any | None = None
    ) -> str | None:
        """Return the explicit resolution for a replayed remote organization item."""

        if (
            self.notes_organization_repository is None
        ):  # pragma: no cover - caller guard
            raise ValueError("Notes organization repository is required")
        repository = repository or self.notes_organization_repository
        row = (
            repository.db.get_connection()
            .execute(
                "SELECT resolution FROM notes_organization_adoption_reviews "
                "WHERE server_profile_id = ? AND dataset_id = ? AND domain = ? "
                "AND remote_object_id = ? AND state = 'resolved' "
                "ORDER BY resolved_at DESC LIMIT 1",
                (
                    repository.server_profile_id,
                    str(envelope.dataset_id),
                    str(envelope.domain),
                    str(envelope.object_id),
                ),
            )
            .fetchone()
        )
        return None if row is None else str(row["resolution"])

    @staticmethod
    def _dump(value: Any) -> Any:
        if hasattr(value, "model_dump"):
            return value.model_dump(mode="json")
        if isinstance(value, list):
            return [LocalFirstSyncService._dump(item) for item in value]
        if isinstance(value, dict):
            return {
                key: LocalFirstSyncService._dump(item) for key, item in value.items()
            }
        return value

    @staticmethod
    def _dump_envelope(envelope: SyncV2Envelope | Mapping[str, Any]) -> dict[str, Any]:
        return LocalFirstSyncService._coerce_envelope(envelope).model_dump(mode="json")

    @staticmethod
    def _coerce_envelope(
        envelope: SyncV2Envelope | Mapping[str, Any],
    ) -> SyncV2Envelope:
        # Deferred import: avoid module-scope tldw_api schema import (task-285 phase 2).
        from tldw_chatbook.tldw_api import SyncV2Envelope

        if isinstance(envelope, SyncV2Envelope):
            return envelope
        return SyncV2Envelope.model_validate(envelope)

    @staticmethod
    def _max_push_batch_size(capabilities: Any, *, fallback_size: int) -> int:
        if not isinstance(capabilities, Mapping):
            return max(1, fallback_size)
        raw_batch_size = capabilities.get("max_batch_size")
        if raw_batch_size is None:
            return max(1, fallback_size)
        batch_size = int(raw_batch_size)
        if batch_size <= 0:
            raise ValueError("Sync v2 max_batch_size must be positive")
        return batch_size

    @staticmethod
    def _chunk_push_items(
        push_items: Sequence[Mapping[str, Any]],
        *,
        batch_size: int,
    ) -> list[list[Mapping[str, Any]]]:
        return [
            list(push_items[index : index + batch_size])
            for index in range(0, len(push_items), batch_size)
        ]

    @staticmethod
    def _push_idempotency_key(
        *,
        dataset_id: str,
        device_id: str,
        cursor: str | None,
        envelopes: list[Mapping[str, Any]],
    ) -> str:
        batch_identity = {
            "cursor": cursor,
            "dataset_id": dataset_id,
            "device_id": device_id,
            "client_envelope_ids": [
                str(envelope.get("client_envelope_id")) for envelope in envelopes
            ],
        }
        encoded = json.dumps(
            batch_identity,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return f"sync-v2-push:{hashlib.sha256(encoded).hexdigest()}"

    def _record_sync_error(
        self,
        *,
        profile: Mapping[str, Any],
        stage: str,
        exc: Exception,
    ) -> None:
        self._persist_profile_state(
            profile=profile,
            dataset_cursors=dict(profile.get("dataset_cursors") or {}),
            last_error=f"{stage}_failed: {exc}",
        )

    def _record_outbox_push_failure(
        self,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None,
        workspace_scope: str | None,
        dataset_id: str,
        outbox_entries: list[Mapping[str, Any]],
        exc: Exception,
    ) -> dict[str, int]:
        return self.state_repository.mark_sync_v2_outbox_push_results(
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
            dataset_id=dataset_id,
            accepted=[],
            rejected=[
                {
                    "client_envelope_id": entry["client_envelope_id"],
                    "error_code": "push_failed",
                    "message": str(exc),
                    "retryable": True,
                }
                for entry in outbox_entries
            ],
            conflicts=[],
        )

    def _record_conflict_reviews(
        self,
        *,
        profile: Mapping[str, Any],
        dataset_id: str,
        outbox_entries: list[Mapping[str, Any]],
        push_conflicts: list[Mapping[str, Any]],
        apply_conflicts: list[Mapping[str, Any]],
    ) -> None:
        if not hasattr(self.state_repository, "record_sync_v2_conflict_review"):
            return
        outbox_by_client_id = {
            str(entry.get("client_envelope_id")): entry
            for entry in outbox_entries
            if entry.get("client_envelope_id")
        }
        for conflict in push_conflicts:
            client_envelope_id = str(conflict.get("client_envelope_id") or "").strip()
            if not client_envelope_id:
                continue
            outbox_entry = outbox_by_client_id.get(client_envelope_id)
            raw_envelope = (
                outbox_entry.get("envelope")
                if isinstance(outbox_entry, Mapping)
                else None
            )
            envelope: Mapping[str, Any] = (
                raw_envelope if isinstance(raw_envelope, Mapping) else {}
            )
            domain = str(envelope.get("domain") or conflict.get("domain") or "sync_v2")
            entity_id = str(envelope.get("entity_id") or client_envelope_id)
            self.state_repository.record_sync_v2_conflict_review(
                server_profile_id=str(profile["server_profile_id"]),
                authenticated_principal_id=profile.get("authenticated_principal_id"),
                workspace_scope=profile.get("workspace_scope"),
                dataset_id=dataset_id,
                domain=domain,
                item_label=f"{domain} {entity_id}",
                cause=self._conflict_cause(conflict),
                local_summary=f"Local pending {domain} change retained after server conflict.",
                remote_summary=str(
                    conflict.get("remote_summary")
                    or "Remote version requires review before overwrite."
                ),
                source_conflict_key=client_envelope_id,
                conflict_kind=str(
                    conflict.get("conflict_type")
                    or conflict.get("error_code")
                    or "push_conflict"
                ),
                recovery_options=self._available_conflict_recovery_options(),
                details=dict(conflict),
            )
        for index, conflict in enumerate(apply_conflicts, start=1):
            client_envelope_id = str(conflict.get("client_envelope_id") or "").strip()
            domain = str(conflict.get("domain") or "sync_v2")
            conflict_kind = str(conflict.get("conflict_type") or "apply_conflict")
            fallback_key = conflict.get("stable_key") or conflict.get("entity_id")
            source_conflict_key = client_envelope_id or str(fallback_key or "").strip()
            if not source_conflict_key:
                source_conflict_key = f"apply-conflict:{domain}:{conflict_kind}:{index}"
            entity_id = str(conflict.get("entity_id") or source_conflict_key)
            self.state_repository.record_sync_v2_conflict_review(
                server_profile_id=str(profile["server_profile_id"]),
                authenticated_principal_id=profile.get("authenticated_principal_id"),
                workspace_scope=profile.get("workspace_scope"),
                dataset_id=dataset_id,
                domain=domain,
                item_label=f"{domain} {entity_id}",
                cause=self._conflict_cause(conflict),
                local_summary=str(
                    conflict.get("local_summary")
                    or f"Local {domain} state blocked remote apply."
                ),
                remote_summary=str(
                    conflict.get("remote_summary")
                    or "Remote envelope could not be applied safely."
                ),
                source_conflict_key=source_conflict_key,
                conflict_kind=conflict_kind,
                recovery_options=self._available_conflict_recovery_options(),
                details=dict(conflict),
            )

    @staticmethod
    def _available_conflict_recovery_options() -> dict[str, str]:
        return {
            "retry": "available",
            "keep-local": "available",
            "accept-remote": "available",
            "duplicate-fork": "available",
            "defer-later": "available",
        }

    @staticmethod
    def _conflict_cause(conflict: Mapping[str, Any]) -> str:
        cause = conflict.get("message") or conflict.get("cause")
        if cause:
            return str(cause)
        conflict_type = conflict.get("conflict_type") or conflict.get("error_code")
        if conflict_type:
            return str(conflict_type)
        return "Sync v2 conflict requires review."

    def _persist_profile_state(
        self,
        *,
        profile: Mapping[str, Any],
        dataset_cursors: Mapping[str, str | int],
        last_error: str | None,
    ) -> dict[str, Any]:
        if last_error is None and profile.get("last_error") in {
            "notes_origin_scope_unproved",
            "notes_origin_scope_mismatch",
            "notes_authority_unavailable",
            "notes_authority_changed",
        }:
            last_error = profile["last_error"]
        return self.state_repository.set_sync_v2_profile_state(
            server_profile_id=str(profile["server_profile_id"]),
            authenticated_principal_id=profile.get("authenticated_principal_id"),
            workspace_scope=profile.get("workspace_scope"),
            profile_mode=str(profile.get("profile_mode") or "local_first"),
            device_id=profile.get("device_id"),
            dataset_id=profile.get("dataset_id"),
            dataset_cursors=dict(dataset_cursors),
            capabilities=dict(profile.get("capabilities") or {}),
            dry_run_metadata=dict(profile.get("dry_run_metadata") or {}),
            last_error=last_error,
            last_mirror_report_id=profile.get("last_mirror_report_id"),
        )

    @staticmethod
    def _rejection_message(results: list[Mapping[str, Any]]) -> str:
        error_codes = [
            str(result.get("error_code"))
            for result in results
            if result.get("error_code")
        ]
        if error_codes:
            return ",".join(error_codes)
        return f"{len(results)} envelope apply rejection(s)"

    @staticmethod
    def _push_partial_failure_message(push_record: Mapping[str, Any]) -> str | None:
        rejected = list(push_record.get("rejected", []))
        conflicts = list(push_record.get("conflicts", []))
        if not rejected and not conflicts:
            return None
        codes = [
            str(item.get("error_code")) for item in rejected if item.get("error_code")
        ]
        codes.extend("conflict" for item in conflicts if item.get("client_envelope_id"))
        if not codes:
            codes.append("unknown")
        return f"push_partial_failure: {','.join(codes)}"

    @staticmethod
    def _apply_conflict_message(conflicts: list[Mapping[str, Any]]) -> str | None:
        conflict_types = [
            str(conflict.get("conflict_type"))
            for conflict in conflicts
            if conflict.get("conflict_type")
        ]
        if not conflict_types:
            return None
        return f"apply_conflict: {','.join(conflict_types)}"

    @classmethod
    def _attention_status_message(
        cls,
        push_record: Mapping[str, Any],
        conflicts: list[Mapping[str, Any]],
    ) -> str | None:
        messages = [
            message
            for message in (
                cls._push_partial_failure_message(push_record),
                cls._apply_conflict_message(conflicts),
            )
            if message
        ]
        if not messages:
            return None
        return "; ".join(messages)
