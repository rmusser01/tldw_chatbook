"""Server-backed sync send/get transport service."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
import os
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from functools import partial, wraps
import json
from pathlib import Path
from threading import get_ident
from typing import TYPE_CHECKING, Any, Literal, Mapping, Optional, Protocol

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
    from ..DB.ChaChaNotes_DB import CharactersRAGDB
    from ..DB.Client_Media_DB_v2 import MediaDatabase
    from ..Notes.notes_publication import NotesPublication
    from ..Notes.notes_replica_repository import NotesReplicaRepository
    from .notes_first_link import NotesFirstLinkResult
    from .notes_first_link_inventory import NotesInventoryAssessment
    from .notes_purge_sync import NotesPurgeOffer
    from ..tldw_api import ClientChangesPayload, SyncV2Envelope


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


async def _enroll_default_home(
    client: ServerSyncClient,
    device: str,
    name: str,
    features: dict,
    *,
    reservation: str,
) -> str:
    """Reserve the authenticated home and device without enrolling a product domain."""
    from ..tldw_api.sync_schemas import (
        SyncV2DeviceRegisterRequest,
        SyncV2ProfileBootstrapRequest,
    )
    from .manual_product_source import _Blocked, _default_dataset

    registration = await client.register_sync_v2_device(
        SyncV2DeviceRegisterRequest(
            device_id=device,
            display_name=name,
            supported_domains=[],
            capabilities=features,
        )
    )
    if registration.device_id != device:
        raise _Blocked("scope_ineligible")
    profile = await client.bootstrap_sync_v2_profile(
        SyncV2ProfileBootstrapRequest(
            device_id=device,
            device_name=name,
            requested_domains=[],
            client_instance={reservation: True},
        )
    )
    return _default_dataset(profile, device, ()).dataset_id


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
    ) -> None:
        self._producer_lifetime = ProducerLifetime()
        self.manual_notes_scope_is_current: Callable[[CharactersRAGDB, str, str, str | None], bool] | None = None
        self.manual_media_scope_is_current: Callable[[MediaDatabase, str, str, str | None], bool] | None = None
        self.client = client
        self.client_provider = client_provider
        self.policy_enforcer = policy_enforcer
        self.state_repository = state_repository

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
    ) -> "ServerSyncService":
        """Build a lazy Sync service over an application server provider.

        Args:
            provider: Runtime provider used to resolve the current server client.
            policy_enforcer: Optional policy boundary for Sync operations.
            state_repository: Optional repository for Sync v2 profile and cursor state.

        Returns:
            A Sync service that retains the provider and repository without building
            or caching a client locally.
        """
        return cls(
            client=None,
            client_provider=provider,
            policy_enforcer=policy_enforcer,
            state_repository=state_repository,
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
        self._enforce("sync.v2.dry_run.server")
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
                    response, persisted, bootstrap_identity,
                )
                return response

        requested = ["notes.note", "chat.conversation", *NOTES_ORGANIZATION_DOMAINS]
        from .notes_purge_sync import enrollment_features

        device = response.get("device") or {}
        features = await asyncio.to_thread(
            enrollment_features,
            self.state_repository,
            response.get("capabilities") or {},
            server_profile_id,
            authenticated_principal_id,
            device_id,
            create=not device.get("registered"),
        )
        request = SyncV2ProfileBootstrapRequest(
            mode="offline_sync",
            device_id=device_id,
            device_name=display_name,
            client_profile_id=bootstrap_identity,
            client_instance=features,
            requested_domains=requested,
            supported_adapter_versions={domain: [1] for domain in requested},
        )
        self._enforce("sync.v2.dry_run.server")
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
            response, persisted, bootstrap_identity,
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
        if (
            persisted
            and persisted.get("device_id")
            and persisted["profile_mode"] == SyncV2ProfileMode.LOCAL_FIRST_SYNC.value
        ):
            identity = state_repository.update_notes_organization_profile(
                persisted, bootstrap_identity=bootstrap_identity
            )
            return persisted, device_id, identity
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
        enrollment: Mapping[str, Any],
        bootstrap_identity: str,
    ) -> None:
        if self.state_repository is None:  # pragma: no cover - guarded by caller
            raise ValueError("Sync state repository is required")
        dataset = response["dataset"]
        self.state_repository.update_notes_organization_profile(
            enrollment,
            bootstrap_identity=bootstrap_identity,
            dataset=dataset,
            capabilities=response.get("capabilities") or {},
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
        if not enrollment_only and not sync_domains:
            raise ValueError("Server does not advertise any requested Sync v2 domains.")

        if enrollment_only:
            from .manual_product_source import reservation_feature

            if (
                not authenticated_principal_id or scope_type != "personal"
                or workspace_scope not in (None, "workspace-default")
            ):
                raise SyncV2EnrollmentError("Manual Sync setup requires the authenticated default personal home.")
            reservation = reservation_feature(capabilities_record.get("compatibility_flags", {}))
            if reservation is None:
                raise SyncV2EnrollmentError(
                    "Upgrade the home server to prepare Manual Sync. It must support device setup before product selection."
                )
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

        features = {}
        if enrollment_only and "notes.note" in sync_domains:
            from .notes_purge_sync import enrollment_features

            features = await asyncio.to_thread(
                enrollment_features,
                self.state_repository,
                capabilities_record,
                server_profile_id,
                authenticated_principal_id,
                existing_device_id,
                create=not existing_dataset_id,
            )
        features["compatibility_flags"] = {
            "chat.reasoning_prefill.v1": True,
            "chat.thinking.v2": True,
            "chat.provider_continuation.v2": True,
            "chat.provider_continuation.v4": True,
        }
        if enrollment_only:
            with ExitStack() as binding:
                if self.client_provider is not None:
                    current = binding.enter_context(
                        self.client_provider.sync_client_for_principal(
                            server_profile_id, authenticated_principal_id
                        )
                    )
                    if current is not client:
                        raise SyncV2EnrollmentError(
                            "The selected Manual Sync account changed."
                        )
                device_id = existing_device_id
                dataset_id = await _enroll_default_home(
                    client,
                    device_id,
                    display_name,
                    features,
                    reservation=reservation,
                )
        else:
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
                        **features,
                    },
                )
            )
            device_record = self._dump(device)
            device_id = str(device_record["device_id"])
            dataset = await client.enroll_sync_v2_dataset(
                SyncV2DatasetEnrollRequest(
                    dataset_id=existing_dataset_id,
                    device_id=device_id,
                    scope_type=scope_type,
                    workspace_id=workspace_scope,
                    domains=sync_domains,
                    encryption_policy=encryption_policy,
                    metadata={"dry_run": True},
                )
            )
            dataset_record = self._dump(dataset)
            dataset_id = str(dataset_record["dataset_id"])

        if enrollment_only:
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
    async def assess_notes_first_link_inventory(
        self,
        *,
        notes_replica_repository: NotesReplicaRepository,
        device_id: str,
        previous: NotesInventoryAssessment | None = None,
        workspace_scope: str | None = None,
        limit: int = 100,
        max_pages: int = 1000,
    ) -> NotesInventoryAssessment:
        """Observe the enrolled server's aggregate inventory against the admitted local Notes owner."""
        from .notes_first_link_inventory import assess_inventory

        self._enforce("sync.v2.restore_manifest.observe.server")
        read_enrollment, _ = self._notes_enrollment_source(
            notes_replica_repository, workspace_scope
        )
        return await assess_inventory(
            notes_replica_repository,
            self.client_provider,
            device_id=device_id,
            read_enrollment=read_enrollment,
            previous=previous,
            workspace_scope=workspace_scope,
            limit=limit,
            max_pages=max_pages,
        )

    def _notes_enrollment_source(
        self, owner: NotesReplicaRepository, workspace_scope: str | None
    ) -> tuple[Callable[[], dict | None], tuple[int, int] | None]:
        provider, state = self.client_provider, self.state_repository
        path = getattr(state, "db_path", None)
        file = Path(path) if path is not None and str(path) != ":memory:" else None

        def generation() -> tuple[int, int] | None:
            if file is None:
                return None
            stat = file.stat()
            return stat.st_dev, stat.st_ino

        try:
            initial = generation()
        except OSError:
            return (lambda: None), None

        def read_enrollment() -> dict | None:
            if (
                state is not self.state_repository
                or provider is not self.client_provider
            ):
                return None
            try:
                if generation() != initial:
                    return None
            except OSError:
                return None
            read = getattr(state, "get_sync_v2_profile_state", None)
            if not callable(read):
                return None
            from .manual_database_notes import native_notes_profile

            return native_notes_profile(
                read(
                    server_profile_id=owner.scope[0],
                    authenticated_principal_id=owner.scope[1],
                    workspace_scope=workspace_scope,
                )
            )

        return read_enrollment, initial

    def _notes_first_link_authority(
        self, publication: NotesPublication, workspace_scope: str | None
    ) -> tuple[str, Callable[[], bool]]:
        from .notes_first_link_inventory import _enrollment_revision

        read, generation = self._notes_enrollment_source(
            publication.replica, workspace_scope
        )

        def revision() -> str | None:
            if (
                self.client_provider is None
                or publication.provider is not self.client_provider
            ):
                return None
            return _enrollment_revision(
                read(), publication.replica, publication.device_id, workspace_scope
            )

        selected = revision()
        if selected is None:
            raise PermissionError("Notes first-link enrollment is unavailable")

        def admit() -> bool:
            self._enforce("sync.v2.restore_manifest.observe.server")
            self._enforce("sync.v2.restore.pull.server")
            self._enforce("sync.v2.push.server")
            return revision() == selected

        # Workspace belongs to the binding even if two profile rows share the
        # same timestamp. The Notes owner also pins server, account and device.
        return json.dumps(
            [workspace_scope, generation, selected], separators=(",", ":")
        ), admit

    def preview_manual_database_notes(
        self,
        db: CharactersRAGDB,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None,
        workspace_scope: str | None,
    ) -> dict[str, Any]:
        """Inspect native coverage and pending Notes locally for the displayed Settings scope."""
        from .manual_database_notes import preview

        return preview(
            self,
            db,
            dict(
                server_profile_id=server_profile_id,
                authenticated_principal_id=authenticated_principal_id,
                workspace_scope=workspace_scope,
            ),
        )

    def list_enrolled_database_notes_trash(
        self,
        db: CharactersRAGDB,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None,
        workspace_scope: str | None,
        limit: int,
        offset: int,
        expected_target: tuple | None = None,
    ) -> dict[str, Any] | None:
        """List only this selected and admitted home replica's witnessed local Trash."""
        from .manual_database_notes import list_enrolled_trash

        return list_enrolled_trash(
            self,
            db,
            dict(
                server_profile_id=server_profile_id,
                authenticated_principal_id=authenticated_principal_id,
                workspace_scope=workspace_scope,
            ),
            limit=limit,
            offset=offset,
            expected_target=expected_target,
        )

    def reattach_manual_database_notes(
        self,
        db: CharactersRAGDB,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None,
        workspace_scope: str | None,
    ) -> bool:
        """Restore local editor capture for a previously selected and still admitted source."""
        from .manual_database_notes import reattach

        return reattach(
            self,
            db,
            dict(
                server_profile_id=server_profile_id,
                authenticated_principal_id=authenticated_principal_id,
                workspace_scope=workspace_scope,
            ),
        )

    @_sync_call
    async def enable_manual_database_notes(
        self,
        db: CharactersRAGDB,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None,
        workspace_scope: str | None,
        expected_target: tuple | None = None,
    ) -> dict[str, Any]:
        """Negotiate the default personal Notes home and persist the explicit local selection."""
        from .manual_database_notes import enable

        return await enable(
            self,
            db,
            dict(
                server_profile_id=server_profile_id,
                authenticated_principal_id=authenticated_principal_id,
                workspace_scope=workspace_scope,
            ),
            expected_target=expected_target,
        )

    @_sync_call
    async def run_manual_database_notes(
        self,
        db: CharactersRAGDB,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None,
        workspace_scope: str | None,
        expected_target: tuple | None = None,
        page_size: int = 50,
        max_pages: int = 100,
    ) -> NotesFirstLinkResult:
        """Resume the selected native Notes owner from its last durable filtered checkpoint."""
        from .manual_database_notes import run

        return await run(
            self,
            db,
            dict(
                server_profile_id=server_profile_id,
                authenticated_principal_id=authenticated_principal_id,
                workspace_scope=workspace_scope,
            ),
            expected_target=expected_target,
            page_size=page_size,
            max_pages=max_pages,
        )

    @_sync_call
    async def run_notes_first_link(
        self,
        *,
        publication: NotesPublication,
        workspace_scope: str | None = None,
        page_size: int = 50,
        max_pages: int = 100,
    ) -> NotesFirstLinkResult:
        """Advance first link for a selected Notes writer using its persisted server enrollment."""
        from .notes_first_link import NotesFirstLinkResult, run_notes_first_link

        try:
            revision, admit = self._notes_first_link_authority(
                publication, workspace_scope
            )
        except PermissionError:
            return NotesFirstLinkResult("capture", reason="source_unavailable")
        from .notes_purge_sync import NotesPurgeSync, PurgeUnavailable

        purges = NotesPurgeSync(
            publication,
            state_repository=self.state_repository,
            workspace_scope=workspace_scope,
            admit=admit,
        )
        try:
            return await run_notes_first_link(
                publication,
                enrollment_revision=revision,
                admit=admit,
                page_size=page_size,
                max_pages=max_pages,
                reconcile_deletions=purges.reconcile,
            )
        except PurgeUnavailable:
            return NotesFirstLinkResult(
                "capture", reason="notes_purge_recovery_unavailable"
            )

    @_sync_call
    async def prepare_library_note_purge(
        self,
        db: CharactersRAGDB,
        note_id: str,
        version: int,
        *,
        expected_target: tuple | None = None,
    ) -> NotesPurgeOffer | None:
        """Prepare the enrolled Library action. An independent local library has its own confirmation."""
        from .notes_purge_sync import for_verified_library

        purges = await for_verified_library(self, db, check_unlinked=True)
        if purges is None:
            return None
        if expected_target is not None:
            authority = getattr(purges.writer, "check_local_authority", None)
            if getattr(authority, "target", None) != expected_target:
                return None
        self._enforce("sync.v2.push.server")
        return await purges.preview(note_id, version=version)

    @_sync_call
    async def latest_library_note_purge(
        self, db: CharactersRAGDB, *, barrier_sequence: int | None = None
    ) -> dict | None:
        """Recover progress for Library Trash after a restart or a peer reconnects."""
        from .notes_purge_sync import for_verified_library, offline_receipt_status

        if self.client_provider is None:
            return await asyncio.to_thread(
                offline_receipt_status, self, db, barrier_sequence
            )
        purges = await for_verified_library(self, db)
        return (
            await purges.latest_status(barrier_sequence=barrier_sequence)
            if purges is not None
            else None
        )

    @_sync_call
    async def reconcile_library_note_purges(
        self, db: CharactersRAGDB
    ) -> tuple[str, ...]:
        """Receive outstanding authenticated deletions when this enrolled Library comes online."""
        from .notes_purge_sync import for_verified_library

        purges = await for_verified_library(self, db)
        if purges is None:
            return ()
        try:
            await purges.reconcile()
        except Exception:
            if not purges.removed_local_ids:
                raise
        return tuple(purges.removed_local_ids)

    @_sync_call
    async def review_notes_first_link_collision(
        self,
        *,
        publication: NotesPublication,
        object_id: str,
        workspace_scope: str | None = None,
        review_id: str | None = None,
        frontier: int | None = None,
        choice: Literal["adopt", "keep_both"] | None = None,
        page_size: int = 100,
        max_pages: int = 1000,
    ) -> dict[str, Any]:
        """Show the private comparison or commit the user's choice against its original witness."""
        from .notes_first_link import review_notes_first_link_collision

        revision, admit = self._notes_first_link_authority(publication, workspace_scope)
        return await review_notes_first_link_collision(
            publication,
            enrollment_revision=revision,
            admit=admit,
            object_id=object_id,
            review_id=review_id,
            frontier=frontier,
            choice=choice,
            page_size=page_size,
            max_pages=max_pages,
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
        expected_source: tuple[str, str] | None = None,
    ) -> dict[str, Any]:
        """Pull non-Personal-Context envelopes through the public transport.

        Args:
            dataset_id: Dataset to pull from.
            device_id: Local device identity making the request.
            cursor: Optional cursor for incremental sync.
            domains: Optional domain filter to request and validate.
            page_size: Optional maximum number of envelopes to request.
            include_own_changes: Whether restore flows may include envelopes from this device.
            expected_source: The enrolled server and principal required by a product Notes restore.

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
        source = nullcontext(None)
        if expected_source is not None:
            if self.client is not None or self.client_provider is None:
                raise ValueError("A bound server source is required for Notes restore")
            source = self.client_provider.sync_client_for_principal(*expected_source)
        with source as bound_client:
            return await self._pull_v2_envelopes(
                dataset_id=dataset_id,
                device_id=device_id,
                cursor=cursor,
                domains=domains,
                page_size=page_size,
                include_own_changes=include_own_changes,
                bound_client=bound_client,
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
        bound_client: ServerSyncClient | None = None,
    ) -> dict[str, Any]:
        """Validate and dispatch one pull after its caller proves domain authority."""

        # Deferred import: avoid module-scope tldw_api schema import (task-285 phase 2).
        from ..tldw_api import SyncV2Envelope

        self._enforce("sync.v2.restore.pull.server")
        client = bound_client
        if client is None:
            client = self._require_client()
        response = self._dump(
            await client.pull_sync_v2_envelopes(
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
