"""Idempotently project encrypted profile outbox entries into Sync state."""

from __future__ import annotations

import json
from typing import Any

from tldw_chatbook.Personal_Context.key_protector import ProfileLockedError
from tldw_chatbook.Personal_Context.repository import (
    PersonalContextRepository,
    ProfileIntegrityError,
)
from tldw_chatbook.Personal_Context.sync_outbox import ProfileSyncOutbox
from tldw_chatbook.tldw_api import SyncV2Envelope

from .personal_context_adapter import (
    PersonalContextSyncAdapter,
    PersonalContextSyncValidationError,
)
from .sync_state_repository import SyncStateRepository


class PersonalContextOutboxDispatcher:
    """Cross the profile/Sync database boundary with replay-safe identities."""

    def __init__(
        self, *, profile_outbox: Any, state_repository: Any, adapter: Any
    ) -> None:
        if (
            not isinstance(profile_outbox, ProfileSyncOutbox)
            or not isinstance(profile_outbox.repository, PersonalContextRepository)
            or not isinstance(state_repository, SyncStateRepository)
            or not isinstance(adapter, PersonalContextSyncAdapter)
        ):
            raise ProfileLockedError("personal_context_staging_owner_unavailable")
        repository = profile_outbox.repository
        with repository._operation():
            if (
                state_repository.db_path
                != repository._lifecycle.state_repository.db_path
            ):
                raise ProfileLockedError("personal_context_staging_registry_mismatch")
            manifest = repository.get_manifest()
            if manifest is None or not repository.active_integrity_key_matches(
                adapter._key
            ):
                raise ProfileLockedError("personal_context_staging_owner_unavailable")
            self._repository = repository
            self._profile_id = manifest.profile_id
            self._generation = manifest.purge_generation
        self.profile_outbox = profile_outbox
        self.state_repository = state_repository
        self.adapter = adapter

    def dispatch_pending(
        self,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None,
        workspace_scope: str | None,
        dataset_id: str,
        device_id: str,
        storage_key: bytes,
        limit: int = 100,
        profile_id: str | None = None,
        integrity_key_id: str | None = None,
        key_record_id: str | None = None,
        purge_generation: int | None = None,
        confirmed_cursor: str | None = None,
        _reconciling: bool = False,
        bootstrap_cursor: str | None = None,
    ) -> dict[str, int]:
        """Stage one admitted batch, then receipt and shred each source body."""

        repository = self._repository
        # ponytail: batch-wide serialization; per-entry admission if purge latency grows.
        with repository._operation():
            if (
                not isinstance(self.profile_outbox, ProfileSyncOutbox)
                or self.profile_outbox.repository is not repository
                or not isinstance(self.state_repository, SyncStateRepository)
                or self.state_repository.db_path
                != repository._lifecycle.state_repository.db_path
                or not isinstance(self.adapter, PersonalContextSyncAdapter)
                or not repository.active_integrity_key_matches(self.adapter._key)
            ):
                raise ProfileLockedError("personal_context_staging_owner_stale")
            manifest = repository.get_manifest()
            if manifest is None or (manifest.profile_id, manifest.purge_generation) != (
                self._profile_id,
                self._generation,
            ):
                raise ProfileLockedError("personal_context_staging_owner_stale")
            link = self.state_repository.get_personal_context_link_state(
                server_profile_id=server_profile_id,
                authenticated_principal_id=authenticated_principal_id,
            )
            if link is not None and (
                link["profile_id"] != self._profile_id
                or link["purge_generation"] != self._generation
                or link["integrity_key_id"] != self.adapter._key_id
            ):
                raise ProfileLockedError("personal_context_staging_binding_stale")
            if _reconciling:
                exact = {
                    "state": "reconciling",
                    "dataset_id": dataset_id,
                    "device_id": device_id,
                    "profile_id": profile_id,
                    "integrity_key_id": integrity_key_id,
                    "key_record_id": key_record_id,
                    "purge_generation": purge_generation,
                    "bootstrap_cursor": bootstrap_cursor,
                }
                if link is None or any(
                    link.get(key) != value for key, value in exact.items()
                ):
                    raise ValueError("personal_context_reconciliation_binding_stale")
            elif (
                link is None
                or not self.state_repository.personal_context_sync_enabled(
                    server_profile_id=server_profile_id,
                    authenticated_principal_id=authenticated_principal_id,
                    dataset_id=dataset_id,
                    device_id=device_id,
                    profile_id=(
                        profile_id if profile_id is not None else link["profile_id"]
                    ),
                    integrity_key_id=(
                        integrity_key_id
                        if integrity_key_id is not None
                        else link["integrity_key_id"]
                    ),
                    key_record_id=(
                        key_record_id
                        if key_record_id is not None
                        else link["key_record_id"]
                    ),
                    purge_generation=(
                        purge_generation
                        if purge_generation is not None
                        else link["purge_generation"]
                    ),
                    confirmed_cursor=(
                        confirmed_cursor
                        if confirmed_cursor is not None
                        else link["confirmed_cursor"]
                    ),
                )
            ):
                raise ValueError("personal_context_link_incomplete")

            dispatched = 0
            quarantined = 0
            list_dispatchable = getattr(
                self.profile_outbox,
                "list_dispatchable",
                self.profile_outbox.list_pending,
            )
            for entry in list_dispatchable(limit=limit):
                client_envelope_id = f"personal-context:{entry.outbox_id}"
                try:
                    body = self.profile_outbox.read_body(entry.outbox_id)
                except (
                    json.JSONDecodeError,
                    ProfileIntegrityError,
                    TypeError,
                    UnicodeDecodeError,
                ):
                    body = None
                if body is None:
                    self.profile_outbox.quarantine(
                        entry.outbox_id, "encrypted_body_unavailable"
                    )
                    quarantined += 1
                    continue
                try:
                    envelope = self.adapter.build_envelope(
                        entry=entry,
                        body=body,
                        dataset_id=dataset_id,
                        device_id=device_id,
                    )
                except PersonalContextSyncValidationError:
                    self.profile_outbox.quarantine(
                        entry.outbox_id, "invalid_canonical_object"
                    )
                    quarantined += 1
                    continue
                existing = self.state_repository.get_sync_v2_outbox_entry(
                    server_profile_id=server_profile_id,
                    authenticated_principal_id=authenticated_principal_id,
                    workspace_scope=workspace_scope,
                    dataset_id=dataset_id,
                    client_envelope_id=client_envelope_id,
                )
                if existing is not None:
                    sync_head = self.state_repository.get_sync_v2_remote_head(
                        server_profile_id=server_profile_id,
                        authenticated_principal_id=authenticated_principal_id,
                        workspace_scope=workspace_scope,
                        dataset_id=dataset_id,
                        domain=envelope.domain,
                        object_id=str(envelope.object_id),
                    )
                    expected = self.adapter.build_envelope(
                        entry=entry,
                        body=body,
                        dataset_id=dataset_id,
                        device_id=device_id,
                        sync_head=sync_head,
                    )
                    try:
                        staged = SyncV2Envelope.model_validate(existing["envelope"])
                        restored = self.adapter.restore_from_storage(
                            staged,
                            storage_key=storage_key,
                        )
                        if not _same_staged_copy(restored, expected):
                            raise PersonalContextSyncValidationError(
                                "personal_context_storage_invalid"
                            )
                    except (PersonalContextSyncValidationError, TypeError, ValueError):
                        self.profile_outbox.quarantine(
                            entry.outbox_id,
                            "destination_copy_invalid",
                            preserve_body=True,
                        )
                        quarantined += 1
                        continue
                    self.profile_outbox.acknowledge(entry.outbox_id, client_envelope_id)
                    dispatched += 1
                    continue
                if self.state_repository.has_pending_sync_v2_object(
                    server_profile_id=server_profile_id,
                    authenticated_principal_id=authenticated_principal_id,
                    workspace_scope=workspace_scope,
                    dataset_id=dataset_id,
                    domain=envelope.domain,
                    object_id=str(envelope.object_id),
                    exclude_client_envelope_id=envelope.client_envelope_id,
                ):
                    continue
                sync_head = self.state_repository.get_sync_v2_remote_head(
                    server_profile_id=server_profile_id,
                    authenticated_principal_id=authenticated_principal_id,
                    workspace_scope=workspace_scope,
                    dataset_id=dataset_id,
                    domain=envelope.domain,
                    object_id=str(envelope.object_id),
                )
                envelope = self.adapter.build_envelope(
                    entry=entry,
                    body=body,
                    dataset_id=dataset_id,
                    device_id=device_id,
                    sync_head=sync_head,
                )
                stored_envelope = self.adapter.protect_for_storage(
                    envelope,
                    storage_key=storage_key,
                )
                self.state_repository.enqueue_sync_v2_outbox_envelope(
                    server_profile_id=server_profile_id,
                    authenticated_principal_id=authenticated_principal_id,
                    workspace_scope=workspace_scope,
                    dataset_id=dataset_id,
                    envelope=stored_envelope,
                )
                self._after_destination_enqueue(entry, stored_envelope)
                self.profile_outbox.acknowledge(
                    entry.outbox_id, envelope.client_envelope_id
                )
                dispatched += 1
            return {"dispatched": dispatched, "quarantined": quarantined}

    def dispatch_first_link_reconciliation(self, **kwargs: Any) -> dict[str, int]:
        """Stage only an exact durable reconciling binding before ordinary Sync opens."""

        return self.dispatch_pending(**kwargs, _reconciling=True)

    @staticmethod
    def _after_destination_enqueue(_entry: Any, _envelope: Any) -> None:
        """Test seam for a crash after the durable destination commit."""


def _same_staged_copy(
    restored: SyncV2Envelope,
    expected: SyncV2Envelope,
) -> bool:
    """Compare the complete normalized client envelope before source shredding."""

    return restored.model_dump(mode="json") == expected.model_dump(mode="json")


__all__ = ["PersonalContextOutboxDispatcher"]
