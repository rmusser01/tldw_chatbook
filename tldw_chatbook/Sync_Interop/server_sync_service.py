"""Server-backed sync send/get transport service."""

from __future__ import annotations

import asyncio
import contextvars
import hashlib
import os
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from functools import partial, wraps
from pathlib import Path
from threading import get_ident
from typing import TYPE_CHECKING, Any, Mapping, Optional, Protocol

from tldw_chatbook.Backup_Recovery.runtime_producer_lifetime import (
    ProducerLifetime,
    producer_call,
)

import uuid

from tldw_chatbook.Sync_Interop.sync_state import NOTES_ORGANIZATION_DOMAINS
from tldw_chatbook.Sync_Interop.sync_state import (
    SERVER_TRUSTED_SYNC_POLICY,
    SyncV2EnrollmentError,
    SyncV2ProfileMode,
)
from tldw_chatbook.Sync_Interop.validation import (
    validate_outgoing_envelope_scope,
    validate_pull_pagination_state,
    validate_pulled_response_scope,
    validate_push_response_scope,
)

from ..runtime_policy.bootstrap import build_runtime_api_client_provider_from_config
from ..runtime_policy.types import PolicyDeniedError


def _bootstrap_attention_safe_blockers(blockers: tuple[str, ...]) -> bool:
    """Allow only schema/quota facts to reach the typed bootstrap response."""

    return bool(blockers) and all(
        blocker == "personal_context_schema_incompatible"
        or blocker.startswith("personal_context_quota_incompatible:")
        for blocker in blockers
    )


if TYPE_CHECKING:
    from ..Personal_Context.purge_journal import PurgeJournalVerifier
    from ..Personal_Context.purge_models import (
        PersonalContextPurgeBinding,
        PersonalContextPurgeJournal,
        PersonalContextPurgeReceipt,
    )
    from ..tldw_api import ClientChangesPayload, SyncV2Envelope, TLDWAPIClient


_SYNC_EXECUTION = ContextVar("sync_execution", default=None)


@contextmanager
def _sync_execution_scope(service, *, delegate=False, local=False):
    """Hold observed sync sources; only this same-task call chain may borrow."""
    from tldw_chatbook.Backup_Recovery.activation import execution_scope
    from tldw_chatbook.Backup_Recovery.storage_admission import acquire_storage

    services = [service]
    if delegate and service.server_service is not None:
        services.append(service.server_service)
    sources = [getattr(item, "state_repository", None) for item in services]
    if local:
        sources.append(service.local_store)
    paths = {None}
    for source in sources:
        value = getattr(source, "db_path", None)
        if value is not None and str(value) != ":memory:":
            paths.add(Path(value))
    identity = (os.getpid(), get_ident(), asyncio.current_task())
    previous = _SYNC_EXECUTION.get()
    inherited = (
        previous is not None
        and previous[0] == identity
        and any(item is service for item in previous[1])
    )
    with ExitStack() as scope:
        leases = {}
        for path in sorted(
            paths, key=lambda value: "" if value is None else str(value)
        ):
            if inherited:
                if path not in previous[2]:
                    raise PermissionError("sync_execution_source_changed")
                lease = previous[2][path]
            else:
                lease = scope.enter_context(acquire_storage(path))
            if not scope.enter_context(
                execution_scope(("config", "runtime.sync_state"), path, retained=lease)
            ):
                raise PermissionError("sync_activation_required")
            leases[path] = lease
        token = _SYNC_EXECUTION.set((identity, tuple(services), leases))
        try:
            yield
        finally:
            _SYNC_EXECUTION.reset(token)


def _sync_call(method=None, *, delegate=False, local=False):
    if method is None:
        return partial(_sync_call, delegate=delegate, local=local)

    @producer_call
    @wraps(method)
    async def call(self, *args, **kwargs):
        with _sync_execution_scope(self, delegate=delegate, local=local):
            return await method(self, *args, **kwargs)

    return call


class ServerSyncClient(Protocol):
    """Client methods ServerSyncService calls (TASK-36953.1)."""

    async def acknowledge_sync_v2_device_state(self, *args: Any, **kwargs: Any) -> Any: ...
    async def bootstrap_sync_v2_personal_context(
        self, *args: Any, **kwargs: Any
    ) -> Any: ...
    async def bootstrap_sync_v2_profile(self, *args: Any, **kwargs: Any) -> Any: ...
    async def complete_sync_v2_personal_context_link(
        self, *args: Any, **kwargs: Any
    ) -> Any: ...
    async def enroll_sync_v2_dataset(self, *args: Any, **kwargs: Any) -> Any: ...
    async def get_sync_changes(self, *args: Any, **kwargs: Any) -> Any: ...
    async def get_sync_v2_capabilities(self, *args: Any, **kwargs: Any) -> Any: ...
    async def get_sync_v2_profile(self, *args: Any, **kwargs: Any) -> Any: ...
    async def get_sync_v2_restore_manifest(self, *args: Any, **kwargs: Any) -> Any: ...
    async def list_sync_v2_conflicts(self, *args: Any, **kwargs: Any) -> Any: ...
    async def list_sync_v2_key_recovery_bundles(
        self, *args: Any, **kwargs: Any
    ) -> Any: ...
    async def pull_sync_v2_envelopes(self, *args: Any, **kwargs: Any) -> Any: ...
    async def push_sync_v2_envelopes(self, *args: Any, **kwargs: Any) -> Any: ...
    async def register_sync_v2_device(self, *args: Any, **kwargs: Any) -> Any: ...
    async def resolve_sync_v2_conflict(self, *args: Any, **kwargs: Any) -> Any: ...
    async def send_sync_changes(self, *args: Any, **kwargs: Any) -> Any: ...
    async def store_sync_v2_key_recovery_bundle(
        self, *args: Any, **kwargs: Any
    ) -> Any: ...


class ServerSyncService:
    """Policy-gated access to the server sync transport endpoints."""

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
        client: Optional[ServerSyncClient],
        *,
        client_provider: Any | None = None,
        policy_enforcer: Any | None = None,
        state_repository: Any | None = None,
        purge_ack_signer: Callable[[PersonalContextPurgeReceipt, str], str | None] | None = None,
    ) -> None:
        self._producer_lifetime = ProducerLifetime()
        self.client = client
        self.client_provider = client_provider
        self.policy_enforcer = policy_enforcer
        self.state_repository = state_repository
        self._purge_ack_signer = purge_ack_signer

    @classmethod
    def from_config(
        cls,
        app_config: Mapping[str, Any],
        *,
        policy_enforcer: Any | None = None,
        state_repository: Any | None = None,
    ) -> "ServerSyncService":
        return cls(
            client=None,
            client_provider=build_runtime_api_client_provider_from_config(app_config),
            policy_enforcer=policy_enforcer,
            state_repository=state_repository,
        )

    @classmethod
    def from_server_context_provider(
        cls,
        provider: Any,
        *,
        policy_enforcer: Any | None = None,
        state_repository: Any | None = None,
        purge_ack_signer: Callable[[PersonalContextPurgeReceipt, str], str | None] | None = None,
    ) -> "ServerSyncService":
        """Build a lazy Sync service over an application server provider.

        Args:
            provider: Runtime provider used to resolve the current server client.
            policy_enforcer: Optional policy boundary for Sync operations.
            state_repository: Optional repository for Sync v2 profile and cursor state.
            purge_ack_signer: Optional existing device key for purge control ACKs.

        Returns:
            A Sync service that retains the provider and repository without building
            or caching a client locally.
        """
        return cls(
            client=None,
            client_provider=provider,
            policy_enforcer=policy_enforcer,
            state_repository=state_repository,
            purge_ack_signer=purge_ack_signer,
        )

    def _require_client(self) -> ServerSyncClient:
        if self.client is not None:
            return self.client
        if self.client_provider is not None:
            return self.client_provider.build_client()
        raise ValueError("TLDW API client is required for server sync operations.")

    def _enforce(self, action_id: str) -> None:
        if self.policy_enforcer is None:
            return
        require_allowed = getattr(self.policy_enforcer, "require_allowed", None)
        require_ui_action_allowed = getattr(
            self.policy_enforcer, "require_ui_action_allowed", None
        )
        if callable(require_allowed):
            require_allowed(action_id=action_id)
            return
        if callable(require_ui_action_allowed):
            decision = require_ui_action_allowed(action_id=action_id)
            if decision is not None and getattr(decision, "allowed", True) is False:
                raise PolicyDeniedError(
                    action_id=action_id,
                    reason_code=getattr(decision, "reason_code", None)
                    or "authority_denied",
                    user_message=getattr(decision, "user_message", None)
                    or "Sync action is not allowed.",
                    effective_source=getattr(decision, "effective_source", None)
                    or "server",
                    authority_owner=getattr(decision, "authority_owner", None)
                    or "server",
                )

    @staticmethod
    def _dump(response: Any) -> Any:
        if hasattr(response, "model_dump"):
            return response.model_dump(mode="json")
        if isinstance(response, list):
            return [ServerSyncService._dump(item) for item in response]
        if isinstance(response, dict):
            return {
                key: ServerSyncService._dump(value) for key, value in response.items()
            }
        return response

    @staticmethod
    def _select_advertised_domains(
        requested_domains: list[str],
        supported_domains: list[str],
    ) -> list[str]:
        selected: list[str] = []
        supported = [str(domain) for domain in supported_domains if str(domain).strip()]
        supported_set = set(supported)
        for requested_domain in requested_domains:
            requested = str(requested_domain).strip()
            if not requested:
                continue
            matches = [requested] if requested in supported_set else []
            prefix = f"{requested}."
            matches.extend(domain for domain in supported if domain.startswith(prefix))
            for domain in matches:
                if domain not in selected:
                    selected.append(domain)
        return selected

    @staticmethod
    def _coerce_payload(
        request_data: ClientChangesPayload | Mapping[str, Any],
    ) -> ClientChangesPayload:
        # Deferred import: avoid module-scope tldw_api schema import (task-285 phase 2).
        from ..tldw_api import ClientChangesPayload

        if isinstance(request_data, ClientChangesPayload):
            return request_data
        return ClientChangesPayload.model_validate(request_data)

    @_sync_call
    async def send_changes(
        self,
        request_data: ClientChangesPayload | Mapping[str, Any],
    ) -> dict[str, Any]:
        self._enforce("sync.changes.launch.server")
        payload = self._coerce_payload(request_data)
        return self._dump(await self._require_client().send_sync_changes(payload))

    @_sync_call
    async def get_changes(
        self,
        *,
        client_id: str,
        since_change_id: int = 0,
    ) -> dict[str, Any]:
        self._enforce("sync.changes.observe.server")
        return self._dump(
            await self._require_client().get_sync_changes(
                client_id=client_id,
                since_change_id=since_change_id,
            )
        )

    @_sync_call
    async def bootstrap_notes_organization_profile(
        self,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None,
        workspace_scope: str | None,
        display_name: str,
        client_profile_id: str | None = None,
    ) -> dict[str, Any]:
        """Enroll the complete Notes organization capability in one profile call."""

        from ..tldw_api import SyncV2ProfileBootstrapRequest

        if self.state_repository is None:
            raise ValueError("Sync state repository is required")
        if not server_profile_id or not display_name:
            raise ValueError("server_profile_id and display_name are required")
        self._enforce("sync.v2.profile.bootstrap.server")
        persisted = self.state_repository.get_sync_v2_profile_state(
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
        )
        persisted, device_id, bootstrap_identity = self._ensure_bootstrap_identity(
            persisted,
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
            client_profile_id=client_profile_id,
        )
        client = self._require_client()
        response = self._dump(await client.get_sync_v2_profile(device_id=device_id))
        self._validate_notes_organization_capability(response)
        dataset = response.get("dataset")
        if isinstance(dataset, Mapping):
            enrolled = set(str(domain) for domain in dataset.get("domains") or ())
            organization = set(NOTES_ORGANIZATION_DOMAINS)
            present = enrolled.intersection(organization)
            if present and present != organization:
                raise ValueError(
                    "Server must enroll the complete Notes organization group."
                )
            if present == organization and self._response_device_matches(
                response,
                device_id=device_id,
                client_profile_id=bootstrap_identity,
            ):
                self._validate_notes_organization_dataset(dataset)
                self._persist_notes_organization_profile(
                    response,
                    server_profile_id=server_profile_id,
                    authenticated_principal_id=authenticated_principal_id,
                    workspace_scope=workspace_scope,
                    bootstrap_identity=bootstrap_identity,
                )
                return response

        requested = ["notes.note", "chat.conversation", *NOTES_ORGANIZATION_DOMAINS]
        request = SyncV2ProfileBootstrapRequest(
            mode="offline_sync",
            device_id=device_id,
            device_name=display_name,
            client_profile_id=bootstrap_identity,
            requested_domains=requested,
            supported_adapter_versions={domain: [1] for domain in requested},
        )
        response = self._dump(await client.bootstrap_sync_v2_profile(request))
        self._validate_notes_organization_capability(response)
        dataset = response.get("dataset")
        if not isinstance(dataset, Mapping):
            raise ValueError("Notes organization bootstrap did not return a dataset")
        if not self._response_device_matches(
            response,
            device_id=device_id,
            client_profile_id=bootstrap_identity,
        ):
            raise ValueError("Notes organization bootstrap returned another device")
        self._validate_notes_organization_dataset(dataset)
        self._persist_notes_organization_profile(
            response,
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
            bootstrap_identity=bootstrap_identity,
        )
        return response

    @staticmethod
    def _validate_notes_organization_capability(response: Mapping[str, Any]) -> None:
        capabilities = response.get("capabilities")
        if not isinstance(capabilities, Mapping):
            raise ValueError(
                "Server must advertise the complete Notes organization group."
            )
        advertised = set(str(domain) for domain in capabilities.get("domains") or ())
        required = {"notes.note", "chat.conversation", *NOTES_ORGANIZATION_DOMAINS}
        if not required.issubset(advertised):
            raise ValueError(
                "Server must advertise the complete Notes organization group."
            )
        versions = capabilities.get("supported_adapter_versions")
        if not isinstance(versions, Mapping) or any(
            not isinstance(versions.get(domain), (list, tuple))
            or 1 not in versions[domain]
            for domain in required
        ):
            raise ValueError(
                "Server must advertise adapter version 1 for the complete Notes organization group."
            )

    @staticmethod
    def _validate_notes_organization_dataset(dataset: Mapping[str, Any]) -> None:
        enrolled = set(str(domain) for domain in dataset.get("domains") or ())
        organization = set(NOTES_ORGANIZATION_DOMAINS)
        if enrolled.intersection(organization) != organization:
            raise ValueError(
                "Server must enroll the complete Notes organization group."
            )
        if not {"notes.note", "chat.conversation"}.issubset(enrolled):
            raise ValueError("Notes organization dependencies are not enrolled.")
        if dataset.get("encryption_policy") != "server_trusted_v1":
            raise ValueError(
                "Notes organization requires server_trusted_v1 encryption."
            )
        if not isinstance(dataset.get("notes_organization"), Mapping):
            raise ValueError(
                "Server did not return Notes organization bootstrap status."
            )

    def _ensure_bootstrap_identity(
        self,
        persisted: Mapping[str, Any] | None,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None,
        workspace_scope: str | None,
        client_profile_id: str | None,
    ) -> tuple[Mapping[str, Any], str, str]:
        metadata = persisted.get("dry_run_metadata") if persisted else None
        existing_identity = None
        if isinstance(metadata, Mapping):
            existing = metadata.get("notes_organization_bootstrap_identity")
            if isinstance(existing, str) and existing:
                existing_identity = existing
        bootstrap_identity = existing_identity or client_profile_id or str(uuid.uuid4())
        device_id = str((persisted or {}).get("device_id") or uuid.uuid4())
        durable_metadata = dict(metadata or {})
        durable_metadata["notes_organization_bootstrap_identity"] = bootstrap_identity
        state_repository = self.state_repository
        if state_repository is None:
            raise ValueError("Sync state repository is required")
        state = state_repository.set_sync_v2_profile_state(
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
            profile_mode=SyncV2ProfileMode.LOCAL_FIRST_SYNC.value,
            device_id=device_id,
            dataset_id=(persisted or {}).get("dataset_id"),
            dataset_cursors=(persisted or {}).get("dataset_cursors"),
            capabilities=(persisted or {}).get("capabilities"),
            dry_run_metadata=durable_metadata,
            last_error=(persisted or {}).get("last_error"),
        )
        return state, device_id, bootstrap_identity

    @staticmethod
    def _response_device_matches(
        response: Mapping[str, Any],
        *,
        device_id: str,
        client_profile_id: str,
    ) -> bool:
        device = response.get("device")
        if not isinstance(device, Mapping):
            return False
        if device.get("registered") is not True or device.get("device_id") != device_id:
            return False
        returned_profile_id = device.get("client_profile_id")
        return returned_profile_id in (None, client_profile_id)

    def _persist_notes_organization_profile(
        self,
        response: Mapping[str, Any],
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None,
        workspace_scope: str | None,
        bootstrap_identity: str | None,
    ) -> None:
        if self.state_repository is None:  # pragma: no cover - guarded by caller
            raise ValueError("Sync state repository is required")
        state_repository = self.state_repository
        dataset = response["dataset"]
        device = response.get("device") or {}
        existing = state_repository.get_sync_v2_profile_state(
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
        )
        metadata = dict(existing.get("dry_run_metadata") or {}) if existing else {}
        if bootstrap_identity:
            metadata["notes_organization_bootstrap_identity"] = bootstrap_identity
        metadata["encryption_policy"] = dataset["encryption_policy"]
        state_repository.set_sync_v2_profile_state(
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
            profile_mode=SyncV2ProfileMode.LOCAL_FIRST_SYNC.value,
            device_id=device.get("device_id"),
            dataset_id=dataset.get("dataset_id"),
            dataset_cursors=(existing.get("dataset_cursors") if existing else {}),
            capabilities=dict(response.get("capabilities") or {}),
            dry_run_metadata=metadata,
            last_error=None,
        )

    @_sync_call
    async def run_v2_dry_run(
        self,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None = None,
        workspace_scope: str | None = None,
        display_name: str,
        domains: list[str] | None = None,
        client_version: str | None = None,
        scope_type: str = "personal",
        encryption_policy: str = "client_private_v1",
        profile_mode: str = SyncV2ProfileMode.LOCAL_FIRST_SYNC.value,
        enrollment_only: bool = False,
    ) -> dict[str, Any]:
        """Negotiate Sync v2 state without sending or applying content envelopes.

        Args:
            server_profile_id: Stable identifier for the configured server profile.
            authenticated_principal_id: Optional user or account identity for scoped state.
            workspace_scope: Optional workspace identifier for workspace-scoped datasets.
            display_name: Human-readable device name to register with the server.
            domains: Candidate domains to request for the dataset.
            client_version: Optional Chatbook client version to advertise.
            scope_type: Dataset scope type requested from the server.
            encryption_policy: Sync v2 encryption policy requested for the dataset.
            profile_mode: Sync v2 profile mode to persist with the negotiated state.
            enrollment_only: Prepare the approved M1 profile without probing push or pull.

        Returns:
            Dry-run summary with negotiated device, dataset, domain, cursor, and key setup state.

        Raises:
            ValueError: If state storage is unavailable, required identifiers are missing, or
                the server does not support any requested domains.
            PolicyDeniedError: If runtime policy blocks server Sync v2 dry-run access.
        """
        requested_domains = domains or [
            "notes",
            "chat",
            "workspaces",
            "source_cache",
            "media",
        ]
        if any(
            str(domain).strip() == "personal_context"
            or str(domain).strip().startswith("personal_context.")
            for domain in requested_domains
        ):
            raise ValueError("personal_context_requires_reviewed_first_link")

        # Deferred import: avoid module-scope tldw_api schema import (task-285 phase 2).
        from ..tldw_api import (
            SyncV2CapabilitiesResponse,
            SyncV2DatasetEnrollRequest,
            SyncV2DeviceRegisterRequest,
            SyncV2Envelope,
            SyncV2PushRequest,
        )

        if self.state_repository is None:
            raise ValueError("Sync state repository is required for Sync v2 dry-run.")
        if not server_profile_id:
            raise ValueError("server_profile_id is required")
        if not display_name:
            raise ValueError("display_name is required")

        self._enforce("sync.v2.dry_run.server")
        client = self._require_client()
        profile = self.state_repository.get_sync_v2_profile_state(
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
        )
        existing_device_id = profile["device_id"] if profile else None
        existing_dataset_id = profile["dataset_id"] if profile else None

        capabilities = await client.get_sync_v2_capabilities()
        capabilities_model = (
            capabilities
            if isinstance(capabilities, SyncV2CapabilitiesResponse)
            else SyncV2CapabilitiesResponse.model_validate(capabilities)
        )
        capabilities_record = self._dump(capabilities_model)
        if enrollment_only:
            encryption = capabilities_model.encryption
            if (
                encryption_policy != SERVER_TRUSTED_SYNC_POLICY
                or encryption_policy not in capabilities_model.encryption_policies
                or encryption.get("policy") != encryption_policy
                or encryption.get("ready") is not True
            ):
                raise SyncV2EnrollmentError(
                    "Manual Sync is unavailable. The server does not advertise "
                    "ready server-trusted encryption, which Chatbook requires for setup."
                )
            if existing_dataset_id:
                metadata = profile.get("dry_run_metadata") or {}
                summary = None
                verified_encryption_policy = None
                bootstrap_identity = metadata.get(
                    "notes_organization_bootstrap_identity"
                )
                if (
                    existing_device_id
                    and metadata.get("encryption_policy") == encryption_policy
                    and metadata.get("enrollment_only") is True
                ):
                    summary = dict(metadata)
                elif (
                    existing_device_id
                    and bootstrap_identity
                    and metadata.get("encryption_policy", encryption_policy)
                    == encryption_policy
                ):
                    response = self._dump(
                        await client.get_sync_v2_profile(device_id=existing_device_id)
                    )
                    dataset = response.get("dataset")
                    if (
                        isinstance(dataset, Mapping)
                        and dataset.get("dataset_id") == existing_dataset_id
                        and self._response_device_matches(
                            response,
                            device_id=existing_device_id,
                            client_profile_id=bootstrap_identity,
                        )
                    ):
                        try:
                            self._validate_notes_organization_capability(response)
                            self._validate_notes_organization_dataset(dataset)
                        except ValueError as exc:
                            raise SyncV2EnrollmentError(
                                "Manual Sync setup cannot verify the existing Notes "
                                "organization dataset."
                            ) from exc
                        summary = {"dataset_id": existing_dataset_id}
                        capabilities_record = response["capabilities"]
                        verified_encryption_policy = encryption_policy
                if summary is None:
                    raise SyncV2EnrollmentError(
                        "Manual Sync setup cannot change the trust policy of an "
                        "existing Sync v2 dataset."
                    )
                if not self.state_repository.refresh_sync_v2_profile_capabilities(
                    server_profile_id=server_profile_id,
                    authenticated_principal_id=authenticated_principal_id,
                    workspace_scope=workspace_scope,
                    device_id=existing_device_id,
                    dataset_id=existing_dataset_id,
                    capabilities=capabilities_record,
                    verified_encryption_policy=verified_encryption_policy,
                ):
                    raise SyncV2EnrollmentError(
                        "The existing Sync v2 dataset changed during setup. Try again."
                    )
                return summary
            if authenticated_principal_id is not None or workspace_scope is not None:
                legacy_profile = self.state_repository.get_sync_v2_profile_state(
                    server_profile_id=server_profile_id,
                    authenticated_principal_id=None,
                    workspace_scope=None,
                )
                if legacy_profile and legacy_profile.get("dataset_id"):
                    raise SyncV2EnrollmentError(
                        "Manual Sync setup cannot establish the account or trust "
                        "policy of the existing Sync v2 dataset."
                    )

        # M1 schema: model_dump() produces "domains"; fall back to "supported_domains"
        # for raw-dict responses (e.g. from test stubs that pre-date M1).
        supported_domains = (
            capabilities_record.get("domains")
            or capabilities_record.get("supported_domains")
            or []
        )
        sync_domains = self._select_advertised_domains(
            requested_domains, supported_domains
        )
        if not sync_domains:
            raise ValueError("Server does not advertise any requested Sync v2 domains.")

        if enrollment_only:
            existing_device_id = self.state_repository.reserve_sync_v2_enrollment_device(
                server_profile_id=server_profile_id,
                authenticated_principal_id=authenticated_principal_id,
                workspace_scope=workspace_scope,
                profile_mode=profile_mode,
                proposed_device_id=str(uuid.uuid4()),
            )
            if existing_device_id is None:
                raise SyncV2EnrollmentError(
                    "The Sync v2 dataset changed during setup. Try again."
                )

        device = await client.register_sync_v2_device(
            SyncV2DeviceRegisterRequest(
                device_id=existing_device_id,
                display_name=display_name,
                client_type="chatbook",
                client_version=client_version,
                supported_domains=sync_domains,
                capabilities={
                    "dry_run": True,
                    "protocol_version": "sync-v2-m1",
                },
            )
        )
        device_record = self._dump(device)
        device_id = str(device_record["device_id"])
        if enrollment_only and device_id != existing_device_id:
            raise SyncV2EnrollmentError(
                "Manual Sync is unavailable. The server registered a different device."
            )

        dataset = await client.enroll_sync_v2_dataset(
            SyncV2DatasetEnrollRequest(
                dataset_id=existing_dataset_id,
                device_id=device_id,
                scope_type=scope_type,
                workspace_id=None if enrollment_only else workspace_scope,
                domains=sync_domains,
                encryption_policy=encryption_policy,
                metadata={"dry_run": True},
            )
        )
        dataset_record = self._dump(dataset)
        dataset_id = str(dataset_record["dataset_id"])

        if enrollment_only:
            if (
                dataset_record.get("encryption_policy") != encryption_policy
                or dataset_record.get("scope_type") != scope_type
                or dataset_record.get("key_setup_required") is not False
                or set(dataset_record.get("domains") or ()) != set(sync_domains)
            ):
                raise SyncV2EnrollmentError(
                    "Manual Sync is unavailable. The server returned a dataset "
                    "that does not match the approved enrollment."
                )
            result = {
                "dry_run": True,
                "enrollment_only": True,
                "server_profile_id": server_profile_id,
                "workspace_scope": workspace_scope,
                "device_id": device_id,
                "dataset_id": dataset_id,
                "domains": sync_domains,
                "encryption_policy": encryption_policy,
            }
            if self.state_repository.finish_sync_v2_enrollment(
                server_profile_id=server_profile_id,
                authenticated_principal_id=authenticated_principal_id,
                workspace_scope=workspace_scope,
                profile_mode=profile_mode,
                device_id=device_id,
                dataset_id=dataset_id,
                capabilities=capabilities_record,
                dry_run_metadata=result,
            ):
                return result
            current = self.state_repository.get_sync_v2_profile_state(
                server_profile_id=server_profile_id,
                authenticated_principal_id=authenticated_principal_id,
                workspace_scope=workspace_scope,
            ) or {}
            metadata = current.get("dry_run_metadata") or {}
            if (
                current.get("device_id") == device_id
                and current.get("dataset_id") == dataset_id
                and metadata.get("encryption_policy") == encryption_policy
            ):
                return result
            raise SyncV2EnrollmentError(
                "The Sync v2 dataset changed during setup. Try again."
            )

        pushed = await client.push_sync_v2_envelopes(
            SyncV2PushRequest(dataset_id=dataset_id, device_id=device_id, envelopes=[])
        )
        push_record = self._dump(pushed)
        validate_push_response_scope(
            dataset_id=dataset_id,
            response_dataset_id=push_record.get("dataset_id"),
            submitted_client_envelope_ids=[],
            accepted=push_record.get("accepted", []),
            rejected=push_record.get("rejected", []),
            conflicts=push_record.get("conflicts", []),
        )
        cursor_record = self.state_repository.get_remote_pull_cursor(
            source_authority="server",
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
            domain="sync_v2",
            remote_collection=dataset_id,
        )
        pulled = await client.pull_sync_v2_envelopes(
            dataset_id=dataset_id,
            device_id=device_id,
            cursor=cursor_record.cursor,
            domains=sync_domains,
            page_size=1,
            include_own_changes=False,
        )
        pull_record = self._dump(pulled)
        pulled_envelopes = [
            SyncV2Envelope.model_validate(envelope)
            for envelope in pull_record.get("envelopes", [])
        ]
        validate_pulled_response_scope(
            dataset_id=dataset_id,
            response_dataset_id=pull_record.get("dataset_id"),
            envelopes=pulled_envelopes,
            domains=sync_domains,
            excluded_device_id=device_id,
        )
        validate_pull_pagination_state(
            has_more=pull_record.get("has_more", False),
            next_cursor=pull_record.get("next_cursor"),
            envelope_count=len(pulled_envelopes),
        )

        next_cursor = (
            pull_record.get("next_cursor")
            or push_record.get("next_cursor")
            or cursor_record.cursor
        )
        dataset_cursors = dict(dataset_record.get("cursors") or {})
        if next_cursor is not None:
            dataset_cursors["sync_v2"] = next_cursor
            self.state_repository.set_remote_pull_cursor(
                source_authority="server",
                server_profile_id=server_profile_id,
                authenticated_principal_id=authenticated_principal_id,
                workspace_scope=workspace_scope,
                domain="sync_v2",
                remote_collection=dataset_id,
                cursor=next_cursor,
            )

        result = {
            "dry_run": True,
            "server_profile_id": server_profile_id,
            "workspace_scope": workspace_scope,
            "device_id": device_id,
            "dataset_id": dataset_id,
            "domains": sync_domains,
            "pushed_envelopes": len(push_record.get("accepted", [])),
            "pulled_envelopes": len(pull_record.get("envelopes", [])),
            "next_cursor": next_cursor,
            "key_setup_required": bool(dataset_record.get("key_setup_required", False)),
        }
        self.state_repository.set_sync_v2_profile_state(
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
            profile_mode=profile_mode,
            device_id=device_id,
            dataset_id=dataset_id,
            dataset_cursors=dataset_cursors,
            capabilities=capabilities_record,
            dry_run_metadata=result,
            last_error=None,
        )
        return result

    @_sync_call
    async def bootstrap_personal_context_link(
        self,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None,
        display_name: str,
        wrapping_key_provider: Any,
        client_version: str | None = None,
        required_schema_version: int | None = None,
        required_quotas: Mapping[str, int] | None = None,
        expected_purge_generation: int | None = None,
    ) -> dict[str, Any]:
        """Register secure device custody and fetch a read-only canonical snapshot."""

        from ..tldw_api import (
            SyncPersonalContextBootstrapRequest,
            SyncV2CapabilitiesResponse,
            SyncV2DeviceRegisterRequest,
        )
        from .sync_readiness import (
            PERSONAL_CONTEXT_SYNC_DOMAINS,
            personal_context_sync_readiness,
        )
        from tldw_profile_core import SERIALIZED_SCHEMA_VERSION

        if not server_profile_id or not display_name:
            raise ValueError("personal_context_link_binding_invalid")
        public_key = getattr(wrapping_key_provider, "public_key_pem", None)
        if not isinstance(public_key, str) or not public_key.strip():
            raise ValueError("personal_context_device_key_unavailable")

        self._enforce("sync.v2.personal_context.bootstrap.server")
        client = self._require_client()
        capabilities_response = await client.get_sync_v2_capabilities()
        capabilities = (
            capabilities_response
            if isinstance(capabilities_response, SyncV2CapabilitiesResponse)
            else SyncV2CapabilitiesResponse.model_validate(capabilities_response)
        )
        readiness = personal_context_sync_readiness(
            capabilities, require_writable=False
        )
        if not readiness.write_enabled and not _bootstrap_attention_safe_blockers(
            readiness.blockers
        ):
            raise ValueError(
                ",".join(readiness.blockers) or "personal_context_sync_unavailable"
            )
        profile = (
            self.state_repository.get_sync_v2_profile_state(
                server_profile_id=server_profile_id,
                authenticated_principal_id=authenticated_principal_id,
                workspace_scope=None,
            )
            if self.state_repository is not None
            else None
        )
        device = await client.register_sync_v2_device(
            SyncV2DeviceRegisterRequest(
                device_id=profile["device_id"] if profile else None,
                display_name=display_name,
                client_type="chatbook",
                client_version=client_version,
                supported_domains=list(PERSONAL_CONTEXT_SYNC_DOMAINS),
                capabilities={
                    "protocol_version": "sync-v2-m1",
                    "personal_context": {
                        "schema_version": readiness.negotiated_schema_version
                        or SERIALIZED_SCHEMA_VERSION,
                    },
                    "personal_context_wrapping_public_key": public_key,
                    **(
                        {"personal_context_signed_purge_ack_version": 1}
                        if self._purge_ack_signer is not None
                        else {}
                    ),
                },
            )
        )
        device_id = str(self._dump(device)["device_id"])
        bootstrap_request = SyncPersonalContextBootstrapRequest(
            device_id=device_id,
            required_schema_version=required_schema_version,
            required_quotas=dict(required_quotas or {}),
            expected_purge_generation=expected_purge_generation,
        )
        response = await client.bootstrap_sync_v2_personal_context(bootstrap_request)
        record = self._dump(response)
        if not isinstance(record, dict):
            raise ValueError("personal_context_bootstrap_response_invalid")
        response_quotas = record.get("quotas")
        if (
            not isinstance(response_quotas, dict)
            or not response_quotas
            or not set(bootstrap_request.required_quotas).issubset(response_quotas)
        ):
            raise ValueError("personal_context_bootstrap_quota_map_incomplete")
        return {
            "device_id": device_id,
            **record,
            "_sync_capabilities": {
                "max_batch_size": capabilities.max_batch_size,
            },
        }

    @_sync_call
    async def complete_personal_context_link(
        self,
        *,
        device_id: str,
        dataset_id: str,
        bootstrap_cursor: str,
    ) -> None:
        """Acknowledge the exact reviewed bootstrap after local convergence."""

        from ..tldw_api import SyncPersonalContextLinkCompleteRequest

        self._enforce("sync.v2.personal_context.complete.server")
        await self._require_client().complete_sync_v2_personal_context_link(
            SyncPersonalContextLinkCompleteRequest(
                device_id=device_id,
                dataset_id=dataset_id,
                bootstrap_cursor=bootstrap_cursor,
            )
        )

    @_sync_call
    async def store_v2_recovery_bundle(
        self,
        *,
        dataset_id: str,
        device_id: str | None = None,
        wrapped_key_blob: str,
        kdf_metadata: Mapping[str, Any],
        recovery_hint: str | None = None,
        key_purpose: str = "dataset_recovery",
        rotation_of_key_record_id: str | None = None,
    ) -> dict[str, Any]:
        """Store opaque Sync v2 key recovery material on the server."""
        # Deferred import: avoid module-scope tldw_api schema import (task-285 phase 2).
        from ..tldw_api import SyncV2KeyRecoveryBundleRequest

        self._enforce("sync.v2.keys.store.server")
        request = SyncV2KeyRecoveryBundleRequest(
            dataset_id=dataset_id,
            device_id=device_id,
            key_purpose=key_purpose,
            wrapped_key_blob=wrapped_key_blob,
            kdf_metadata=dict(kdf_metadata),
            recovery_hint=recovery_hint,
            rotation_of_key_record_id=rotation_of_key_record_id,
        )
        return self._dump(
            await self._require_client().store_sync_v2_key_recovery_bundle(request)
        )

    @_sync_call
    async def list_v2_recovery_bundles(
        self,
        *,
        dataset_id: str,
        device_id: str | None = None,
        key_purpose: str | None = "dataset_recovery",
    ) -> dict[str, Any]:
        """Fetch opaque Sync v2 key recovery material from the server."""

        self._enforce("sync.v2.keys.retrieve.server")
        return self._dump(
            await self._require_client().list_sync_v2_key_recovery_bundles(
                dataset_id=dataset_id,
                device_id=device_id,
                key_purpose=key_purpose,
            )
        )

    @_sync_call
    async def get_v2_restore_manifest(
        self,
        *,
        dataset_ids: list[str] | None = None,
        domains: list[str] | None = None,
    ) -> dict[str, Any]:
        """Fetch metadata-only Sync v2 restore manifest records from the server."""

        self._enforce("sync.v2.restore_manifest.observe.server")
        return self._dump(
            await self._require_client().get_sync_v2_restore_manifest(
                dataset_ids=dataset_ids,
                domains=domains,
            )
        )

    @_sync_call
    async def push_v2_envelopes(
        self,
        *,
        dataset_id: str,
        device_id: str,
        envelopes: list[SyncV2Envelope | Mapping[str, Any]],
        domains: list[str] | None = None,
        idempotency_key: str | None = None,
        last_known_cursor: str | None = None,
    ) -> dict[str, Any]:
        """Push non-Personal-Context envelopes through the public transport.

        Args:
            dataset_id: Dataset receiving the envelopes.
            device_id: Local device identity that produced the envelopes.
            envelopes: Sync v2 envelopes or envelope dictionaries to push.
            domains: Optional domain allow-list for scoped outgoing validation.
            idempotency_key: Optional stable key for retry-safe server dispatch.
            last_known_cursor: Optional cursor known before this push.

        Returns:
            Server push response after dataset, envelope ID, and batch integrity validation.

        Raises:
            ValueError: If outgoing envelopes or the server response violate Sync v2 scope.
            PolicyDeniedError: If runtime policy blocks server Sync v2 push access.
        """
        candidate_domains = set(domains or ())
        for envelope in envelopes:
            domain = (
                envelope.get("domain")
                if isinstance(envelope, Mapping)
                else getattr(envelope, "domain", None)
            )
            if isinstance(domain, str):
                candidate_domains.add(domain)
        if any(
            domain == "personal_context"
            or domain.startswith("personal_context.")
            for domain in candidate_domains
        ):
            raise ValueError("personal_context_requires_reviewed_first_link")
        return await self._push_v2_envelopes(
            dataset_id=dataset_id,
            device_id=device_id,
            envelopes=envelopes,
            domains=domains,
            idempotency_key=idempotency_key,
            last_known_cursor=last_known_cursor,
        )

    async def _push_v2_envelopes(
        self,
        *,
        dataset_id: str,
        device_id: str,
        envelopes: list[SyncV2Envelope | Mapping[str, Any]],
        domains: list[str] | None = None,
        idempotency_key: str | None = None,
        last_known_cursor: str | None = None,
    ) -> dict[str, Any]:
        """Validate and dispatch one push after its caller proves domain authority."""

        # Deferred import: avoid module-scope tldw_api schema import (task-285 phase 2).
        from ..tldw_api import SyncV2Envelope, SyncV2PushRequest

        self._enforce("sync.v2.push.server")
        coerced_envelopes = [
            envelope
            if isinstance(envelope, SyncV2Envelope)
            else SyncV2Envelope.model_validate(envelope)
            for envelope in envelopes
        ]
        validate_outgoing_envelope_scope(
            dataset_id=dataset_id,
            device_id=device_id,
            envelopes=coerced_envelopes,
            domains=(
                domains
                if domains is not None
                else sorted({str(envelope.domain) for envelope in coerced_envelopes})
            ),
        )
        request = SyncV2PushRequest(
            dataset_id=dataset_id,
            device_id=device_id,
            envelopes=coerced_envelopes,
            idempotency_key=idempotency_key,
            last_known_cursor=last_known_cursor,
        )
        response = self._dump(
            await self._require_client().push_sync_v2_envelopes(request)
        )
        validate_push_response_scope(
            dataset_id=dataset_id,
            response_dataset_id=response.get("dataset_id"),
            submitted_client_envelope_ids=[
                envelope.client_envelope_id for envelope in coerced_envelopes
            ],
            accepted=response.get("accepted", []),
            rejected=response.get("rejected", []),
            conflicts=response.get("conflicts", []),
        )
        return response

    @_sync_call
    async def _push_v2_personal_context_first_link(
        self, **kwargs: Any
    ) -> dict[str, Any]:
        """Private push reached only from exact reviewed first-link convergence."""

        return await self._push_v2_envelopes(**kwargs)

    @_sync_call
    async def _push_v2_personal_context_complete(
        self, **kwargs: Any
    ) -> dict[str, Any]:
        """Private push reached only after LocalFirst validates the exact receipt."""

        return await self._push_v2_envelopes(**kwargs)

    @_sync_call
    async def pull_v2_envelopes(
        self,
        *,
        dataset_id: str,
        device_id: str,
        cursor: str | None = None,
        domains: list[str] | None = None,
        page_size: int | None = None,
        include_own_changes: bool = False,
    ) -> dict[str, Any]:
        """Pull non-Personal-Context envelopes through the public transport.

        Args:
            dataset_id: Dataset to pull from.
            device_id: Local device identity making the request.
            cursor: Optional cursor for incremental sync.
            domains: Optional domain filter to request and validate.
            page_size: Optional maximum number of envelopes to request.
            include_own_changes: Whether restore flows may include envelopes from this device.

        Returns:
            Server pull response after dataset, domain, device, and pagination validation.

        Raises:
            ValueError: If pulled envelopes or pagination state violate Sync v2 scope.
            PolicyDeniedError: If runtime policy blocks server Sync v2 pull access.
        """
        if domains and any(
            domain == "personal_context"
            or domain.startswith("personal_context.")
            for domain in domains
        ):
            raise ValueError("personal_context_requires_reviewed_first_link")
        return await self._pull_v2_envelopes(
            dataset_id=dataset_id,
            device_id=device_id,
            cursor=cursor,
            domains=domains,
            page_size=page_size,
            include_own_changes=include_own_changes,
        )

    async def _pull_v2_envelopes(
        self,
        *,
        dataset_id: str,
        device_id: str,
        cursor: str | None = None,
        domains: list[str] | None = None,
        page_size: int | None = None,
        include_own_changes: bool = False,
    ) -> dict[str, Any]:
        """Validate and dispatch one pull after its caller proves domain authority."""

        # Deferred import: avoid module-scope tldw_api schema import (task-285 phase 2).
        from ..tldw_api import SyncV2Envelope

        self._enforce("sync.v2.restore.pull.server")
        response = self._dump(
            await self._require_client().pull_sync_v2_envelopes(
                dataset_id=dataset_id,
                device_id=device_id,
                cursor=cursor,
                domains=domains,
                page_size=page_size,
                include_own_changes=include_own_changes,
            )
        )
        envelopes = [
            SyncV2Envelope.model_validate(envelope)
            for envelope in response.get("envelopes", [])
        ]
        validate_pulled_response_scope(
            dataset_id=dataset_id,
            response_dataset_id=response.get("dataset_id"),
            envelopes=envelopes,
            domains=domains,
            excluded_device_id=None if include_own_changes else device_id,
        )
        validate_pull_pagination_state(
            has_more=response.get("has_more", False),
            next_cursor=response.get("next_cursor"),
            envelope_count=len(envelopes),
        )
        return response

    @_sync_call
    async def _pull_v2_personal_context_first_link(
        self,
        *,
        dataset_id: str,
        device_id: str,
        cursor: str | None,
        domains: list[str],
        page_size: int | None,
        include_own_changes: bool,
    ) -> dict[str, Any]:
        """Private transport used only by the exact reviewed reconciliation path."""

        return await self._pull_v2_envelopes(
            dataset_id=dataset_id,
            device_id=device_id,
            cursor=cursor,
            domains=domains,
            page_size=page_size,
            include_own_changes=include_own_changes,
        )

    @_sync_call
    async def _pull_v2_personal_context_complete(self, **kwargs: Any) -> dict[str, Any]:
        """Private transport reached only after LocalFirst validates the exact receipt."""

        return await self._pull_v2_envelopes(**kwargs)

    def _capture_purge_peer(
        self,
        binding: PersonalContextPurgeBinding,
        *,
        expected_peer: tuple | None = None,
    ) -> tuple[Any, ...]:
        """Capture current authentication without treating a link row as proof.

        Static clients and missing runtime observations are not peer/account proof.
        Runtime revision catches a selection switch even when it switches back.
        """

        from ..runtime_policy.server_event_scope import (
            event_principal_id_from_active_context,
        )

        provider = self.client_provider
        snapshot = getattr(getattr(provider, "runtime_context", None), "snapshot", None)
        get_context = getattr(provider, "get_active_context", None)
        if (
            not callable(snapshot)
            or not callable(get_context)
            or self.state_repository is None
            or self.client is not None
        ):
            raise ValueError("personal_context_purge_authenticated_context_required")
        state, revision = snapshot()
        if (
            state.active_source != "server"
            or not state.server_configured
            or state.server_auth_state != "authenticated"
            or state.active_server_id != binding.server_profile_id
        ):
            raise ValueError("personal_context_purge_authenticated_context_required")
        context = get_context()
        principal = event_principal_id_from_active_context(context)
        if (
            context.active_server_id != binding.server_profile_id
            or principal != binding.authenticated_principal_id
        ):
            raise ValueError("personal_context_purge_account_mismatch")
        identity = (
            context.active_server_id,
            context.base_url,
            context.auth_method,
            context.credential_source,
            hashlib.sha256((context.auth_token or "").encode("utf-8")).hexdigest(),
            tuple(sorted(context.server_headers.items())),
        )
        if expected_peer is not None and (
            (state, revision) != expected_peer[1:3] or identity != expected_peer[3]
        ):
            raise ValueError("personal_context_purge_context_changed")
        # Revalidation must not rebuild/invalidate an already-used async client
        # from this native worker. Cold creation is safe before its first await.
        client = (
            expected_peer[0]
            if expected_peer is not None
            else getattr(provider, "_cached_client", None) or self._require_client()
        )
        bearer = context.auth_method in {"bearer", "custom_token"}
        if (
            client.base_url != context.base_url.rstrip("/")
            or (client.bearer_token if bearer else client.token) != context.auth_token
            or (client.token if bearer else client.bearer_token) is not None
        ):
            raise ValueError("personal_context_purge_peer_mismatch")
        if snapshot() != (state, revision):
            raise ValueError("personal_context_purge_context_changed")
        return client, state, revision, identity

    def _purge_peer_sources(self) -> tuple[Any, ...]:
        """Capture pure identity/generation vetoes, never resolve native custody."""

        provider = self.client_provider
        credentials = getattr(provider, "_credential_store", None)
        return (
            provider,
            getattr(provider, "runtime_context", None),
            self.state_repository,
            credentials,
            getattr(credentials, "_read_generation", None),
            getattr(provider, "_cached_client", None),
            getattr(provider, "_cached_client_key", None),
        )

    def _require_purge_peer_sources(self, peer: tuple, sources: tuple) -> None:
        """Pure post-await veto; cached observations cannot grant peer authority."""

        now = self._purge_peer_sources()
        if (
            any(now[index] is not sources[index] for index in (0, 1, 2, 3, 5))
            or now[4] != sources[4]
            or now[6] != sources[6]
            or sources[1].snapshot() != peer[1:3]
            or (sources[5] is not None and sources[5] is not peer[0])
        ):
            raise ValueError("personal_context_purge_context_changed")

    async def _purge_local[Result](self, operation: Callable[[], Result]) -> Result:
        """Settle finite original-owner work before propagating cancellation."""

        originals = self._purge_peer_sources()[:3]

        def invoke() -> Result:
            if any(
                now is not before
                for now, before in zip(
                    self._purge_peer_sources()[:3], originals, strict=True
                )
            ):
                raise ValueError("personal_context_purge_context_changed")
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
            except Exception:  # noqa: BLE001 - settled original failure propagates below
                break
        if cancellation is not None:
            work.exception()
            raise cancellation
        result = work.result()
        if any(
            now is not before
            for now, before in zip(
                self._purge_peer_sources()[:3], originals, strict=True
            )
        ):
            raise ValueError("personal_context_purge_context_changed")
        return result

    def _capture_purge_context(
        self,
        binding: PersonalContextPurgeBinding,
        *,
        expected_peer: tuple | None = None,
    ) -> tuple[Any, ...]:
        """Require the original exact live link for ordinary control transport."""

        peer = self._capture_purge_peer(binding, expected_peer=expected_peer)
        link = self.state_repository.get_personal_context_link_state(
            server_profile_id=binding.server_profile_id,
            authenticated_principal_id=binding.authenticated_principal_id,
        )
        expected = {
            name: getattr(binding, name)
            for name in (
                "server_profile_id",
                "authenticated_principal_id",
                "authority_id",
                "dataset_id",
                "device_id",
                "profile_id",
                "integrity_key_id",
                "key_record_id",
            )
        }
        expected["purge_generation"] = binding.linked_generation
        if (
            link is None
            or link.get("state") not in {"complete", "attention_required"}
            or any(link.get(name) != value for name, value in expected.items())
        ):
            raise ValueError("personal_context_purge_link_mismatch")
        if self.client_provider.runtime_context.snapshot() != peer[1:3]:
            raise ValueError("personal_context_purge_context_changed")
        return (*peer, link)

    @_sync_call
    async def _pull_v2_personal_context_purge(
        self,
        *,
        binding: PersonalContextPurgeBinding,
        cursor: str | None = None,
        expected_peer: tuple | None = None,
        require_current: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        """Receive purge controls only; never update ordinary cursors or content."""

        from ..tldw_api import PersonalContextPurgePullResponse, SyncV2PullRequest

        self._enforce("sync.v2.restore.pull.server")
        if require_current is not None:
            require_current()

        def capture() -> tuple[tuple, tuple]:
            captured = self._capture_purge_context(binding, expected_peer=expected_peer)
            return captured, self._purge_peer_sources()

        captured, sources = await self._purge_local(capture)

        def require_pure() -> None:
            self._enforce("sync.v2.restore.pull.server")
            if require_current is not None:
                require_current()
            self._require_purge_peer_sources(captured[:4], sources)

        require_pure()
        request = SyncV2PullRequest(
            dataset_id=binding.dataset_id,
            device_id=binding.device_id,
            cursor=cursor,
            domains=["personal_context.purge"],
            page_size=100,
        )
        response = await captured[0].pull_sync_v2_personal_context_purge(request)
        require_pure()
        current = await self._purge_local(
            lambda: self._capture_purge_context(binding, expected_peer=captured[:4])
        )
        require_pure()
        if current != captured:
            raise ValueError("personal_context_purge_context_changed")
        page = PersonalContextPurgePullResponse.model_validate(self._dump(response))
        if page.dataset_id != binding.dataset_id:
            raise ValueError("personal_context_purge_dataset_mismatch")
        seen = set()
        for envelope in page.envelopes:
            identity = (envelope.envelope_id, envelope.client_envelope_id)
            if any(part in seen for part in identity):
                raise ValueError("personal_context_purge_duplicate_identity")
            seen.update(identity)
            if (
                envelope.dataset_id != binding.dataset_id
                or envelope.object_id != binding.profile_id
                or envelope.routing_metadata.integrity_key_id
                != binding.integrity_key_id
            ):
                raise ValueError("personal_context_purge_binding_mismatch")
        # The server's purge fallback may keep the supplied cursor unchanged.
        # Null pages remain retryable; only numeric cursors admit ordering checks.
        if (
            page.next_cursor is not None
            and page.next_cursor.isascii()
            and page.next_cursor.isdecimal()
        ):
            minimum = (
                int(cursor)
                if cursor is not None and cursor.isascii() and cursor.isdecimal()
                else max((item.server_cursor for item in page.envelopes), default=0)
            )
            if int(page.next_cursor) < minimum:
                raise ValueError("personal_context_purge_cursor_regression")
        return page.model_dump(mode="json")

    @_sync_call
    async def _ack_v2_personal_context_purge(
        self, *, receipt: PersonalContextPurgeReceipt, applied_at: str
    ) -> dict[str, Any]:
        """Send the exact control ACK; journal/cleanup authorization is upstream.

        This private transport has no production caller until the committed-journal
        recovery coordinator supplies proof of every owner's completed cleanup.
        """

        self._enforce("sync.v2.push.server")
        binding = receipt.binding
        captured = self._capture_purge_context(binding)
        response = await self._send_personal_context_purge_ack(
            client=captured[0], receipt=receipt, applied_at=applied_at
        )
        self._enforce("sync.v2.push.server")
        if self._capture_purge_context(binding) != captured:
            raise ValueError("personal_context_purge_context_changed")
        return response

    def _require_purge_ack_sources(
        self, journal_verifier: PurgeJournalVerifier, sources: tuple[Any, ...]
    ) -> None:
        """Never replace the captured service or independently protected proof."""

        current = (
            self.state_repository,
            journal_verifier._lifecycle,
            journal_verifier._lifecycle.state_repository,
            journal_verifier._protector,
        )
        if (
            any(
                now is not original
                for now, original in zip(current, sources[:4], strict=True)
            )
            or current[2]._require_purge_custody() is not sources[4]
        ):
            raise ValueError("personal_context_purge_context_changed")

    async def _committed_purge_ack_journal(
        self,
        receipt: PersonalContextPurgeReceipt,
        journal_verifier: PurgeJournalVerifier,
        sources: tuple[Any, ...],
    ) -> PersonalContextPurgeJournal:
        """Settle original creator-owned proof reads through repeated cancellation."""

        def verify() -> PersonalContextPurgeJournal:
            self._require_purge_ack_sources(journal_verifier, sources)
            return journal_verifier.require_committed(
                receipt, allowed_phases=("keys_removed", "acknowledged")
            )

        return await self._purge_local(verify)

    @_sync_call
    async def acknowledge_committed_personal_context_purge(
        self,
        *,
        receipt: PersonalContextPurgeReceipt,
        journal_verifier: PurgeJournalVerifier,
        expected_peer: tuple | None = None,
        require_current: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        """ACK exact complete cleanup proof without a mutable link or content key.

        The coordinator owns local acknowledged-phase publication. This method
        authenticates the existing journal before sending and after settlement;
        it does not refetch a barrier, recreate state or advance any cursor.
        """

        from ..Personal_Context.lifecycle import PersonalContextLifecycle
        from ..Personal_Context.purge_journal import (
            PurgeJournalError,
            PurgeJournalVerifier,
            PurgeReceiptProtector,
        )
        from ..Personal_Context.purge_models import PersonalContextPurgeReceipt
        from .sync_state_repository import SyncStateRepository

        if (
            not isinstance(receipt, PersonalContextPurgeReceipt)
            or not isinstance(journal_verifier, PurgeJournalVerifier)
            or not isinstance(journal_verifier._lifecycle, PersonalContextLifecycle)
            or not isinstance(journal_verifier._protector, PurgeReceiptProtector)
            or not isinstance(self.state_repository, SyncStateRepository)
            or not isinstance(
                journal_verifier._lifecycle.state_repository, SyncStateRepository
            )
            or not self.state_repository.is_durable
            or self.state_repository.db_path
            != journal_verifier._lifecycle.state_repository.db_path
        ):
            raise PurgeJournalError()
        custodian = (
            journal_verifier._lifecycle.state_repository._require_purge_custody()
        )
        if journal_verifier._protector is not custodian:
            raise PurgeJournalError()
        sources = (
            self.state_repository,
            journal_verifier._lifecycle,
            journal_verifier._lifecycle.state_repository,
            journal_verifier._protector,
            custodian,
        )
        self._enforce("sync.v2.push.server")
        if require_current is not None:
            require_current()

        def capture() -> tuple[tuple, tuple]:
            peer = self._capture_purge_peer(
                receipt.binding, expected_peer=expected_peer
            )
            return peer, self._purge_peer_sources()

        peer, peer_sources = await self._purge_local(capture)

        def require_pure() -> None:
            self._enforce("sync.v2.push.server")
            if require_current is not None:
                require_current()
            self._require_purge_ack_sources(journal_verifier, sources)
            self._require_purge_peer_sources(peer, peer_sources)

        require_pure()

        def validate_current() -> None:
            self._enforce("sync.v2.push.server")
            self._require_purge_ack_sources(journal_verifier, sources)
            if self._capture_purge_peer(receipt.binding, expected_peer=peer) != peer:
                raise ValueError("personal_context_purge_context_changed")

        async def validate_peer() -> None:
            require_pure()
            await self._purge_local(validate_current)
            require_pure()

        journal = await self._committed_purge_ack_journal(
            receipt, journal_verifier, sources
        )
        await validate_peer()
        signer = self._purge_ack_signer
        signature = None
        if signer is not None:
            signature = await self._purge_local(lambda: signer(receipt, journal.applied_at))
            await validate_peer()
            if self._purge_ack_signer is not signer:
                raise PurgeJournalError()
        response = await self._send_personal_context_purge_ack(
            client=peer[0], receipt=receipt, applied_at=journal.applied_at,
            signature=signature,
        )
        await validate_peer()
        confirmed = await self._committed_purge_ack_journal(
            receipt, journal_verifier, sources
        )
        await validate_peer()
        if confirmed.applied_at != journal.applied_at:
            raise PurgeJournalError()
        return response

    async def _send_personal_context_purge_ack(
        self,
        *,
        client: TLDWAPIClient,
        receipt: PersonalContextPurgeReceipt,
        applied_at: str,
        signature: str | None = None,
    ) -> dict[str, Any]:
        """Reuse adapter-one ACK wire and exact echo checks, without admission."""

        from ..tldw_api import (
            SyncDeviceAcknowledgmentsRequest,
            SyncDeviceAcknowledgmentsResponse,
            SyncDeviceDomainAckRequest,
        )

        binding = receipt.binding
        ack = SyncDeviceDomainAckRequest(
            domain="personal_context.purge",
            through_server_sequence=receipt.server_cursor,
            adapter_version=1,
            applied_at=applied_at,
            idempotency_key=receipt.ack_idempotency_key,
        )
        request = SyncDeviceAcknowledgmentsRequest(
            dataset_id=binding.dataset_id,
            device_id=binding.device_id,
            domain_acks=[ack],
        )
        response = await (
            client.acknowledge_sync_v2_device_state(request, purge_signature=signature)
            if signature is not None
            else client.acknowledge_sync_v2_device_state(request)
        )
        confirmed = SyncDeviceAcknowledgmentsResponse.model_validate(
            self._dump(response)
        )
        stored = confirmed.domain_acks.get("personal_context.purge")
        if (
            confirmed.dataset_id != binding.dataset_id
            or confirmed.device_id != binding.device_id
            or stored is None
        ):
            raise ValueError("personal_context_purge_ack_mismatch")
        expected = {
            **ack.model_dump(mode="json"),
            "dataset_id": binding.dataset_id,
            "device_id": binding.device_id,
        }
        if any(getattr(stored, name) != value for name, value in expected.items()):
            raise ValueError("personal_context_purge_ack_mismatch")
        return confirmed.model_dump(mode="json")

    @_sync_call
    async def list_v2_conflicts(
        self,
        *,
        dataset_id: str,
        status: str = "unresolved",
    ) -> list[dict[str, Any]]:
        """List Sync v2 conflicts that remain visible until explicitly resolved."""

        self._enforce("sync.v2.conflicts.observe.server")
        return self._dump(
            await self._require_client().list_sync_v2_conflicts(
                dataset_id=dataset_id,
                status=status,
            )
        )

    @_sync_call
    async def resolve_v2_conflict(
        self,
        *,
        conflict_id: str,
        action: str,
        resolution_envelope: Mapping[str, Any] | None = None,
        resolved_by_device_id: str | None = None,
        notes: str | None = None,
    ) -> dict[str, Any]:
        """Resolve a Sync v2 conflict via the server conflict API."""
        # Deferred import: avoid module-scope tldw_api schema import (task-285 phase 2).
        from ..tldw_api import SyncV2ConflictResolveRequest

        self._enforce("sync.v2.conflicts.resolve.server")
        request = SyncV2ConflictResolveRequest(
            conflict_id=conflict_id,
            action=action,
            resolution_envelope=resolution_envelope,
            resolved_by_device_id=resolved_by_device_id,
            notes=notes,
        )
        return self._dump(
            await self._require_client().resolve_sync_v2_conflict(conflict_id, request)
        )
