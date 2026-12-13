"""Restore manifest and selective pull helpers for Sync v2."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Any, TYPE_CHECKING

from tldw_chatbook.Sync_Interop.crypto import unwrap_recovery_bundle
from tldw_chatbook.Sync_Interop.sync_state import NOTES_ORGANIZATION_DOMAINS
from tldw_chatbook.Sync_Interop.validation import (
    validate_pull_pagination_state,
    validate_pulled_response_scope,
)

if TYPE_CHECKING:
    from tldw_chatbook.Notes.notes_organization_repository import (
        NotesOrganizationRepository,
    )
    from tldw_chatbook.Notes.notes_replica_repository import NotesReplicaRepository
    from tldw_chatbook.tldw_api import SyncV2Envelope


class SyncRestoreService:
    """Interpret restore manifests and apply selected Sync v2 envelopes."""

    def __init__(
        self,
        *,
        server_service: Any,
        local_store: Any,
        dataset_keys: dict[str, bytes] | None = None,
        notes_organization_repository: NotesOrganizationRepository | None = None,
        notes_replica_repository: NotesReplicaRepository | None = None,
    ) -> None:
        self.server_service = server_service
        self.local_store = local_store
        self.dataset_keys = dataset_keys if dataset_keys is not None else {}
        self.notes_organization_repository = notes_organization_repository
        self.notes_replica_repository = notes_replica_repository

    async def fetch_manifest(
        self,
        *,
        dataset_ids: list[str] | None = None,
        domains: list[str] | None = None,
    ) -> dict[str, Any]:
        return self._dump(
            await self.server_service.get_v2_restore_manifest(
                dataset_ids=dataset_ids,
                domains=domains,
            )
        )

    async def preview_restore(
        self,
        *,
        dataset_ids: list[str] | None = None,
        domains: list[str] | None = None,
    ) -> dict[str, Any]:
        manifest = await self.fetch_manifest(dataset_ids=dataset_ids, domains=domains)
        datasets = [
            self._preview_dataset(dataset) for dataset in manifest.get("datasets", [])
        ]
        return {
            "datasets": datasets,
            "devices": manifest.get("devices", []),
            "generated_at": manifest.get("generated_at"),
            "filters_applied": manifest.get("filters_applied", {}),
        }

    async def restore_selection(
        self,
        *,
        server_profile_id: str | None = None,
        authenticated_principal_id: str | None = None,
        dataset_id: str,
        device_id: str,
        domains: list[str],
        cursor: str | None = None,
        page_size: int | None = None,
        dataset_key: bytes | None = None,
        recovery_secret: str | bytes | None = None,
        recovery_key_purpose: str | None = "dataset_recovery",
        recovery_device_id: str | None = None,
        key_record_id: str | None = None,
    ) -> dict[str, Any]:
        # Deferred import: avoid module-scope tldw_api schema import (task-285 phase 2).
        from tldw_chatbook.tldw_api import SyncV2Envelope

        selected_notes = "notes.note" in domains
        if selected_notes and cursor is None:
            # Omitting the cursor resumes the server's delivery watermark, which
            # may already include a page the local owner has yet to commit.
            cursor = "0"
        notes_owner = self.notes_replica_repository if selected_notes else None
        admission = nullcontext(True)
        if selected_notes:
            from tldw_chatbook.Backup_Recovery.activation import execution_scope

            if notes_owner is None or notes_owner.scope != (
                server_profile_id,
                authenticated_principal_id,
                dataset_id,
            ):
                raise ValueError("A matching authenticated Notes replica is required")
            admission = execution_scope(
                ("config", "runtime.sync_state", "db.chachanotes.primary"),
                Path(notes_owner.db_path),
            )
        server_trusted_only = bool(domains) and all(
            domain == "notes.note" or domain in NOTES_ORGANIZATION_DOMAINS
            for domain in domains
        )
        if (
            self.notes_organization_repository is not None
            and any(domain in NOTES_ORGANIZATION_DOMAINS for domain in domains)
            and server_profile_id is None
        ):
            raise ValueError(
                "server_profile_id is required to restore Notes organization domains"
            )
        with admission as allowed:
            if not allowed:
                raise PermissionError("Notes replica restore requires active storage")
            key = None
            if not server_trusted_only:
                key = await self._resolve_dataset_key(
                    dataset_id=dataset_id,
                    dataset_key=dataset_key,
                    recovery_secret=recovery_secret,
                    recovery_key_purpose=recovery_key_purpose,
                    recovery_device_id=recovery_device_id,
                    key_record_id=key_record_id,
                )
            pulled = self._dump(
                await self.server_service.pull_v2_envelopes(
                    dataset_id=dataset_id,
                    device_id=device_id,
                    cursor=cursor,
                    domains=domains,
                    page_size=page_size,
                    include_own_changes=True,
                    **(
                        {"expected_source": notes_owner.scope[:2]}
                        if notes_owner is not None
                        else {}
                    ),
                )
            )
            if selected_notes and notes_owner is not self.notes_replica_repository:
                raise ValueError("The Notes replica changed during restore")
            from tldw_chatbook.Sync_Interop.envelope_applier import SyncEnvelopeApplier

            applier = SyncEnvelopeApplier(
                notes_replica_repository=notes_owner,
                dataset_id=dataset_id,
                dataset_key=key,
                local_store=self.local_store,
                notes_organization_repository=self.notes_organization_repository,
                notes_organization_server_profile_id=server_profile_id,
            )
            envelopes = [
                SyncV2Envelope.model_validate(envelope)
                for envelope in pulled.get("envelopes", [])
            ]
            validate_pulled_response_scope(
                dataset_id=dataset_id,
                response_dataset_id=pulled.get("dataset_id"),
                envelopes=envelopes,
                domains=domains,
            )
            if not selected_notes and any(
                env.domain == "notes.note" for env in envelopes
            ):
                raise ValueError("An explicit canonical Notes selection is required")
            validate_pull_pagination_state(
                has_more=pulled.get("has_more", False),
                next_cursor=pulled.get("next_cursor"),
                envelope_count=len(envelopes),
            )
            results = []
            blocked = False
            for envelope in envelopes:
                result = applier.apply(envelope)
                results.append(result)
                if selected_notes and result["status"] in {"conflict", "rejected"}:
                    blocked = True
                    break
            return {
                "dataset_id": dataset_id,
                "domains": list(domains),
                "applied": sum(
                    1 for result in results if result.get("status") == "applied"
                ),
                "rejected": self._rejected_results(envelopes, results),
                "conflicts": [
                    result["conflict"]
                    for result in results
                    if result.get("status") == "conflict" and "conflict" in result
                ],
                "next_cursor": cursor if blocked else pulled.get("next_cursor"),
                "has_more": not blocked and bool(pulled.get("has_more", False)),
                "results": results,
            }

    async def _resolve_dataset_key(
        self,
        *,
        dataset_id: str,
        dataset_key: bytes | None,
        recovery_secret: str | bytes | None,
        recovery_key_purpose: str | None,
        recovery_device_id: str | None,
        key_record_id: str | None,
    ) -> bytes:
        key = dataset_key or self.dataset_keys.get(dataset_id)
        if key is not None:
            return key
        if recovery_secret is None:
            raise ValueError(
                "dataset key is required to restore encrypted Sync v2 envelopes"
            )

        response = self._dump(
            await self.server_service.list_v2_recovery_bundles(
                dataset_id=dataset_id,
                device_id=recovery_device_id,
                key_purpose=recovery_key_purpose,
            )
        )
        records = list(response.get("key_records", []))
        if key_record_id is not None:
            records = [
                record
                for record in records
                if record.get("key_record_id") == key_record_id
            ]
        if not records:
            raise ValueError(
                "key recovery bundle is required to restore encrypted Sync v2 envelopes"
            )
        last_error: ValueError | None = None
        for record in records:
            try:
                return unwrap_recovery_bundle(record, recovery_secret=recovery_secret)
            except ValueError as exc:
                last_error = exc
        raise ValueError("Failed to recover dataset key") from last_error

    async def list_conflicts(
        self,
        *,
        dataset_id: str,
        status: str = "unresolved",
    ) -> list[dict[str, Any]]:
        conflicts = await self.server_service.list_v2_conflicts(
            dataset_id=dataset_id,
            status=status,
        )
        return self._dump(conflicts)

    def _preview_dataset(self, dataset: dict[str, Any]) -> dict[str, Any]:
        dataset_id = str(dataset["dataset_id"])
        encryption_policy = dataset.get("encryption_policy")
        has_local_key = dataset_id in self.dataset_keys
        recovery_available = bool(dataset.get("key_recovery_available", False))
        restore_status = "restorable"
        if encryption_policy == "client_private_v1":
            if has_local_key:
                restore_status = "restorable_with_local_key"
            elif recovery_available:
                restore_status = "recovery_available"
            else:
                restore_status = "locked"
        return {
            **dataset,
            "has_local_key": has_local_key,
            "restore_status": restore_status,
        }

    @staticmethod
    def _rejected_results(
        envelopes: list[SyncV2Envelope],
        results: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        rejected = []
        for envelope, result in zip(envelopes, results, strict=False):
            if result.get("status") != "rejected":
                continue
            rejected.append(
                {
                    **result,
                    "client_envelope_id": envelope.client_envelope_id,
                    "domain": envelope.domain,
                    "entity_id": envelope.entity_id,
                    "stable_key": envelope.stable_key,
                    "operation": envelope.operation,
                }
            )
        return rejected

    @staticmethod
    def _dump(value: Any) -> Any:
        if hasattr(value, "model_dump"):
            return value.model_dump(mode="json")
        if isinstance(value, list):
            return [SyncRestoreService._dump(item) for item in value]
        if isinstance(value, dict):
            return {key: SyncRestoreService._dump(item) for key, item in value.items()}
        return value
