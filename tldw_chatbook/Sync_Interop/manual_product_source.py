"""Admission for an explicitly selected native product in Settings Manual Sync."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from tldw_chatbook.Backup_Recovery.activation import execution_scope
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.Notes.notes_purge_restore import restored_generation
from tldw_chatbook.Workspaces.models import DEFAULT_WORKSPACE_ID

from .sync_state import SERVER_TRUSTED_SYNC_POLICY

if TYPE_CHECKING:
    from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase


class _Blocked(PermissionError):
    """An admission check failed with a user-safe reason code."""


def reservation_feature(flags: Mapping[str, object]) -> str | None:
    """Select a server-negotiated bootstrap that never opens a product stream."""
    for feature in ("manual_profile_reservation_v1", "reading_bookmarks_v1"):
        if flags.get(feature) is True:
            return feature
    return None


def _device_matches(profile, device: str) -> None:
    if not profile.device or not profile.device.registered:
        raise _Blocked("device_revoked")
    if profile.device.device_id != device or profile.device.client_type != "chatbook":
        raise _Blocked("source_unavailable")


def _default_dataset(profile, device: str, domains: tuple[str, ...]):
    _device_matches(profile, device)
    dataset = profile.dataset
    if (
        not profile.profile_bootstrapped
        or not profile.user_id
        or dataset is None
        or not dataset.default_personal
        or dataset.scope != "personal"
        or dataset.client_family != "chatbook"
        or dataset.dataset_id != profile.active_dataset_id
        or dataset.encryption_policy != SERVER_TRUSTED_SYNC_POLICY
        or not set(domains).issubset(dataset.domains)
    ):
        raise _Blocked("scope_ineligible")
    return dataset


def _generation(path: Path) -> tuple[int, int]:
    info = path.stat()
    return info.st_dev, info.st_ino


class NativeProductSource:
    """Pin the enrollment, physical product store, state store and account credential."""

    selection_key: str
    domains: tuple[str, ...]
    database_type = CharactersRAGDB
    owner_key = "db.chachanotes.primary"
    runtime_guard = "manual_notes_scope_is_current"

    def __init__(self, service, db: CharactersRAGDB | MediaDatabase, scope: dict) -> None:
        self.service, self.db, self.scope = service, db, scope
        self.provider, self.state = service.client_provider, service.state_repository
        self.server = scope["server_profile_id"]
        self.principal = scope["authenticated_principal_id"]
        if (
            not self.server
            or not self.principal
            or scope["workspace_scope"] not in (None, DEFAULT_WORKSPACE_ID)
        ):
            raise _Blocked("scope_ineligible")
        if self.provider is None or service.client is not None:
            raise _Blocked("source_unavailable")
        self.product_id, self.state_id = (
            _generation(db.db_path),
            _generation(Path(self.state.db_path)),
        )
        self.profile = self.state.get_sync_v2_profile_state(**scope)
        if not self.profile:
            raise _Blocked("enrollment_required")
        metadata = self.profile["dry_run_metadata"]
        if (
            self.profile["source_authority"] != "server"
            or self.profile["profile_mode"] != "local_first_sync"
            or not self.profile["dataset_id"]
            or not self.profile["device_id"]
            or metadata.get("enrollment_only") is not True
            or metadata.get("encryption_policy") != SERVER_TRUSTED_SYNC_POLICY
            or not set(self.domains).issubset(metadata.get("domains", ()))
        ):
            raise _Blocked("enrollment_required")
        self.device = self.profile["device_id"]
        self.storage_generation = restored_generation()
        self.selection = metadata.get(self.selection_key)
        self.credential_binding = self._credential_binding()
        self.check()
        if self.selection is not None:
            if (
                not isinstance(self.selection, dict)
                or self.selection.get("source_identity") != list(self.product_id)
                or self.selection.get("state_identity") != list(self.state_id)
                or self.selection.get("storage_generation") != self.storage_generation
            ):
                raise _Blocked("storage_changed")
            if (
                self.selection.get("adapter_version") != 1
                or self.selection.get("credential_binding") != self.credential_binding
                or self.selection.get("device_id") != self.device
                or self.selection.get("enrollment_revision")
                != self.profile["updated_at"]
                or self.selection.get("enrolled_dataset_id")
                != self.profile["dataset_id"]
                or not self.selection.get("dataset_id")
            ):
                raise _Blocked("source_unavailable")
        self.validate_profile()

    def validate_profile(self) -> None:
        """Check the product-specific capability or the existing selection."""
        raise NotImplementedError

    @property
    def target(self) -> tuple:
        return self.target_for(self.selection)

    def target_for(self, selection: Mapping[str, object] | None) -> tuple[bytes]:
        """Bind a current or newly accepted selection to the same captured owner."""
        identity = (
            self.server,
            self.principal,
            self.scope["workspace_scope"],
            self.device,
            self.profile["dataset_id"],
            self.profile["updated_at"],
            self.product_id,
            self.state_id,
            self.storage_generation,
            self.credential_binding,
            selection,
        )
        return (
            hashlib.sha256(
                json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
            ).digest(),
        )

    def _credential_binding(self) -> str | None:
        read = getattr(self.provider, "notes_capture_identity", None)
        if read is not None:
            return read(self.server, self.principal)
        # Standalone providers may support only an active, already scoped server.
        with self.provider.sync_client_for_principal(self.server, self.principal):
            return None

    def check(self) -> None:
        """Recheck the observed runtime and enrollment before every commitment or transfer."""
        self.check_runtime()
        current = self.state.get_sync_v2_profile_state(**self.scope)
        if (
            not current
            or any(
                current[k] != self.profile[k]
                for k in ("device_id", "dataset_id", "updated_at", "profile_mode")
            )
            or not isinstance(current.get("dry_run_metadata"), dict)
            or current["dry_run_metadata"].get(self.selection_key) != self.selection
            or current["dry_run_metadata"].get("enrollment_only") is not True
            or current["dry_run_metadata"].get("encryption_policy")
            != SERVER_TRUSTED_SYNC_POLICY
            or not set(self.domains).issubset(
                current["dry_run_metadata"].get("domains", ())
            )
        ):
            raise _Blocked("source_unavailable")

    def check_runtime(self) -> None:
        if (
            self.service.state_repository is not self.state
            or self.service.client_provider is not self.provider
            or self.service.client is not None
        ):
            raise _Blocked("source_unavailable")
        if (
            _generation(self.db.db_path) != self.product_id
            or _generation(Path(self.state.db_path)) != self.state_id
            or restored_generation() != self.storage_generation
        ):
            raise _Blocked("storage_changed")
        guard = getattr(self.service, self.runtime_guard, None)
        if guard is not None and not guard(
            self.db, self.server, self.principal, self.scope["workspace_scope"]
        ):
            raise _Blocked("source_unavailable")
        if self._credential_binding() != self.credential_binding:
            raise _Blocked("source_unavailable")

    def require_server(self) -> None:
        runtime = getattr(self.provider, "runtime_context", None)
        if runtime is not None and runtime.state.active_source != "server":
            raise _Blocked("source_unavailable")
        self.service._enforce("sync.v2.restore_manifest.observe.server")
        self.service._enforce("sync.v2.restore.pull.server")
        self.service._enforce("sync.v2.push.server")


@contextmanager
def _source(
    service,
    db: CharactersRAGDB | MediaDatabase,
    scope: dict,
    expected_target: tuple | None = None,
    *,
    source_type: type[NativeProductSource],
) -> Iterator[NativeProductSource]:
    state_path = getattr(getattr(service, "state_repository", None), "db_path", None)
    if (
        not isinstance(db, source_type.database_type)
        or db.is_memory_db
        or not db.db_path.is_file()
        or not state_path
        or str(state_path) == ":memory:"
        or not Path(state_path).is_file()
    ):
        raise _Blocked("source_unavailable")
    with (
        service._producer_lifetime.operation(),
        execution_scope(
            ("config", "runtime.sync_state"), Path(state_path)
        ) as state_active,
        execution_scope(
            ("config", "runtime.sync_state", source_type.owner_key), db.db_path
        ) as product_active,
    ):
        if not state_active or not product_active:
            raise _Blocked("source_unavailable")
        source = source_type(service, db, scope)
        if expected_target is not None and source.target != expected_target:
            raise _Blocked("source_unavailable")
        yield source
