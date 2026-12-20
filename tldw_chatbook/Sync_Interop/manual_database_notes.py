"""Explicit Settings selection of the enrolled account's native Database Notes owner."""

from __future__ import annotations

import asyncio
import sqlite3
from typing import TYPE_CHECKING, Awaitable, Callable

from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_chatbook.DB.base_db import operation_owned_connection
from tldw_chatbook.Notes.notes_first_link_store import NotesFirstLinkStore
from tldw_chatbook.Notes.notes_publication import NotesPublication
from tldw_chatbook.Notes.notes_replica_repository import NotesReplicaRepository
from tldw_chatbook.runtime_policy.types import PolicyDeniedError
from tldw_chatbook.tldw_api.exceptions import TLDWAPIError
from tldw_chatbook.tldw_api.notes_purge import PurgeScope
from tldw_chatbook.tldw_api.sync_schemas import SyncV2ProfileBootstrapRequest

from .manual_product_source import (
    NativeProductSource,
    _Blocked,
    _default_dataset,
    _device_matches,
    _source as product_source,
    reservation_feature,
)
from . import notes_purge_sync
from .notes_first_link import (
    NotesFirstLinkResult,
    api_block_reason,
    run_notes_first_link,
)
from .sync_state import SERVER_TRUSTED_SYNC_POLICY

if TYPE_CHECKING:
    from tldw_chatbook.Sync_Interop.server_sync_service import ServerSyncService
    from tldw_chatbook.tldw_api.sync_schemas import (
        SyncV2DeviceRegisterRequest,
        SyncV2DeviceRegisterResponse,
        SyncV2ProfileBootstrapResponse,
    )

DOMAIN = "notes.note"
SELECTION = "manual_database_notes"
_BASE_DOMAINS = {DOMAIN, "chat.conversation", "chat.message"}


_ERRORS = (
    OSError,
    ValueError,
    sqlite3.Error,
    CharactersRAGDBError,
    TLDWAPIError,
    PolicyDeniedError,
    RecoveryRequired,
    notes_purge_sync.PurgeUnavailable,
)


def _reason(error: Exception) -> str:
    if isinstance(error, _Blocked):
        return error.args[0]
    if isinstance(error, PolicyDeniedError):
        return "permission_denied"
    if isinstance(error, notes_purge_sync.PurgeUnavailable):
        return "notes_purge_recovery_unavailable"
    if isinstance(error, TLDWAPIError):
        return api_block_reason(error)
    return "source_unavailable"


def uses_default_home(capabilities: dict, domains: list[str]) -> bool:
    """The metadata-only canonical bootstrap may request the base Settings domains."""
    flags = capabilities.get("compatibility_flags", {})
    selected = set(domains)
    return selected <= _BASE_DOMAINS and (
        DOMAIN in selected
        and flags.get(notes_purge_sync.PROOF_REGISTRATION) is True
        or {"chat.conversation", "chat.message"} <= selected
        and flags.get("chat_first_link_capture_v1") is True
    )


async def enroll_default_home(
    register_device: Callable[[SyncV2DeviceRegisterRequest], Awaitable[SyncV2DeviceRegisterResponse]],
    bootstrap_profile: Callable[[SyncV2ProfileBootstrapRequest], Awaitable[SyncV2ProfileBootstrapResponse]],
    device: str, name: str, features: dict, *, reservation: str,
) -> str:
    """Reserve the authenticated home and device without enrolling a product domain."""
    from ..tldw_api.sync_schemas import SyncV2DeviceRegisterRequest

    registration = await register_device(
        SyncV2DeviceRegisterRequest(device_id=device, display_name=name, supported_domains=[], capabilities=features)
    )
    if registration.device_id != device:
        raise _Blocked("scope_ineligible")
    profile = await bootstrap_profile(
        SyncV2ProfileBootstrapRequest(
            device_id=device, device_name=name, requested_domains=[], client_instance={reservation: True},
        )
    )
    return _default_dataset(profile, device, ()).dataset_id


def native_notes_profile(profile: dict | None) -> dict | None:
    """Resolve only the selected native Notes dataset; leave generic enrollment intact."""
    if not profile:
        return profile
    selection = (profile.get("dry_run_metadata") or {}).get(SELECTION)
    if (
        isinstance(selection, dict)
        and selection.get("domain") == DOMAIN
        and selection.get("enrollment_revision") == profile.get("updated_at")
        and selection.get("device_id") == profile.get("device_id")
        and selection.get("enrolled_dataset_id") == profile.get("dataset_id")
        and isinstance(selection.get("dataset_id"), str)
        and selection["dataset_id"]
    ):
        return {**profile, "dataset_id": selection["dataset_id"]}
    return profile


class _NativeSource(NativeProductSource):
    selection_key = SELECTION
    domains = (DOMAIN,)

    def validate_profile(self) -> None:
        if self.selection is not None:
            if (
                native_notes_profile(self.profile) is self.profile
                or PurgeScope.model_validate(
                    self.selection.get("purge_scope")
                ).dataset_id
                != self.selection["dataset_id"]
            ):
                raise _Blocked("source_unavailable")
        elif not uses_default_home(self.profile["capabilities"], [DOMAIN]):
            raise _Blocked("server_upgrade_required")

    def authorize_selection(self, dataset: str) -> None:
        self.check_runtime()
        self.check_product(dataset)
        self.service._enforce("sync.v2.push.server")
        with self.provider.sync_client_for_principal(self.server, self.principal):
            pass

    def __call__(self) -> None:
        """An ordinary editor retains an unverified marker if its owner cannot prove capture."""
        try:
            self.check()
        except _ERRORS:
            raise PermissionError("Database Notes capture is unverified") from None

    def publication_allowed(self) -> bool:
        self.check()
        return True

    def require_proof(self) -> str:
        proof = notes_purge_sync.replica_proof(self.server, self.principal, self.device)
        if not proof:
            raise _Blocked("replica_proof_unavailable")
        return proof

    def check_product(self, dataset: str | None = None) -> None:
        with self.db.transaction() as cursor:
            if getattr(self.db._local, "notes_restore_gate", None) is not None:
                raise _Blocked("notes_purge_recovery_unavailable")
            bindings = cursor.execute("""SELECT server_profile_id,authenticated_principal_id,
                dataset_id,device_id,source_dev,source_ino FROM note_sync_publish_bindings""")
            for server, principal, bound_dataset, device, dev, ino in bindings:
                if (dev, ino) != self.product_id:
                    raise _Blocked("storage_changed")
                if (
                    (server, principal, device)
                    != (self.server, self.principal, self.device)
                    or dataset is not None
                    and dataset != bound_dataset
                ):
                    raise _Blocked("scope_ineligible")
            if cursor.execute(
                """SELECT 1 FROM (
                SELECT server_profile_id,authenticated_principal_id,dataset_id FROM note_sync_purge_scopes
                UNION ALL SELECT server_profile_id,authenticated_principal_id,dataset_id FROM note_sync_replica_heads)
                WHERE server_profile_id<>? OR authenticated_principal_id<>? OR (? IS NOT NULL AND dataset_id<>?)
                LIMIT 1""",
                (self.server, self.principal, dataset, dataset),
            ).fetchone():
                raise _Blocked("scope_ineligible")

    def preview(self) -> dict:
        self.require_server()
        self.check_product(self.selection["dataset_id"] if self.selection else None)
        self.require_proof()
        with self.db.transaction() as cursor:
            counts = cursor.execute("""SELECT count(*),count(*) FILTER (WHERE deleted=1),
                (SELECT count(*) FROM (
                    SELECT id FROM notes n WHERE NOT EXISTS
                        (SELECT 1 FROM note_sync_replica_heads h WHERE h.local_note_id=n.id)
                    UNION SELECT local_note_id FROM note_sync_publish_intents
                    UNION SELECT local_note_id FROM note_sync_first_link_changes
                    UNION SELECT object_id FROM note_sync_purge_pending_items))
                FROM notes""").fetchone()
        self.check()
        self.require_server()
        return dict(
            enabled=self.selection is not None,
            can_enable=self.selection is None,
            pending_count=counts[2],
            local_count=counts[0],
            trashed_count=counts[1],
            reason=None,
            target=self.target,
        )

    async def negotiate(self, *, enable: bool) -> dict:
        self.require_server()
        proof = await asyncio.to_thread(self.require_proof)
        with self.provider.sync_client_for_principal(
            self.server, self.principal
        ) as client:
            profile = await client.get_sync_v2_profile(device_id=self.device)
            self.check()
            _device_matches(profile, self.device)
            if (
                enable
                and self.selection is None
                and (
                    not profile.profile_bootstrapped and profile.dataset is None
                    or reservation_feature(profile.capabilities.compatibility_flags) is not None
                )
            ):
                # Legacy Settings enrolled an independent preview-only dataset. The
                # explicit selection may initialize the account's native Notes home.
                self.service._enforce("sync.v2.dry_run.server")
                instance = (
                    {"manual_product_dataset_id": profile.active_dataset_id}
                    if profile.active_dataset_id and profile.capabilities.compatibility_flags.get("manual_profile_reservation_v1") is True
                    else {}
                )
                profile = await client.bootstrap_sync_v2_profile(
                    SyncV2ProfileBootstrapRequest(device_id=self.device, requested_domains=[DOMAIN], client_instance=instance)
                )
                self.check()
            dataset = _default_dataset(profile, self.device, self.domains).dataset_id
            if self.selection and dataset != self.selection.get("dataset_id"):
                raise _Blocked("scope_ineligible")
            self.check_product(dataset)
            capability = await client.get_sync_v2_capabilities(dataset_id=dataset)
            self.check()
            if (
                DOMAIN not in capability.domains
                or 1 not in capability.supported_adapter_versions.get(DOMAIN, ())
                or 1 not in capability.writable_adapter_versions.get(DOMAIN, ())
                or not {"upsert", "tombstone"}.issubset(
                    capability.operations.get(DOMAIN, ())
                )
                or capability.encryption.get("ready") is not True
                or capability.encryption.get("policy") != SERVER_TRUSTED_SYNC_POLICY
                or SERVER_TRUSTED_SYNC_POLICY not in capability.encryption_policies
            ):
                raise _Blocked("server_upgrade_required")
            purge_scope = notes_purge_sync._verified_feature_scope(capability, dataset)
            if purge_scope is None:
                raise _Blocked(
                    "notes_purge_recovery_unavailable"
                    if self.selection
                    or capability.compatibility_flags.get(
                        notes_purge_sync.PROOF_REGISTRATION
                    )
                    is True
                    else "server_upgrade_required"
                )
            if purge_scope["owner_id"] != profile.user_id:
                raise _Blocked("scope_ineligible")
            selected = dict(
                domain=DOMAIN,
                adapter_version=1,
                dataset_id=dataset,
                device_id=self.device,
                source_identity=list(self.product_id),
                state_identity=list(self.state_id),
                storage_generation=self.storage_generation,
                enrolled_dataset_id=self.profile["dataset_id"],
                enrollment_revision=self.profile["updated_at"],
                purge_scope=purge_scope,
                credential_binding=self.credential_binding,
            )
            if self.selection is not None and selected != self.selection:
                raise _Blocked("notes_purge_recovery_unavailable")
            if enable:
                # Exercise both metadata-only contracts, including the home check of
                # this installation's independent key. Never capture or acknowledge here.
                observation = await client.get_sync_v2_notes_first_link_inventory(
                    dataset_id=dataset, device_id=self.device, offset=0, limit=1
                )
                self.check()
                if (observation.dataset_id, observation.device_id) != (
                    dataset,
                    self.device,
                ):
                    raise _Blocked("scope_ineligible")
                await client.get_notes_purge_barriers(
                    scope=purge_scope,
                    device_id=self.device,
                    proof=proof,
                    after=0,
                    limit=1,
                )
                self.check()
        return selected

    def attach(self):
        with notes_purge_sync.publication_attachment_lock:
            selected = self.selection
            self.check_product(selected["dataset_id"])
            writer = getattr(self.db, "_notes_publication", None)
            prior = getattr(writer, "check_local_authority", None)
            if not (
                isinstance(prior, _NativeSource)
                and prior.service is self.service
                and prior.target == self.target
                and writer.provider is self.provider
            ):
                replica = NotesReplicaRepository(
                    self.db,
                    server_profile_id=self.server,
                    authenticated_principal_id=self.principal,
                    dataset_id=selected["dataset_id"],
                    server_owner_user_id=selected["purge_scope"]["owner_id"],
                )
                writer = NotesPublication(
                    replica,
                    device_id=self.device,
                    client_provider=self.provider,
                    publication_allowed=self.publication_allowed,
                    check_local_authority=self,
                )
                # Enrollment has no content traffic. The owner keeps its existing
                # sequence floor across restart, including an unacknowledged push.
                writer.attach_writer(last_server_sequence=0, exclusive_source=True)
            revision, admit = self.service._notes_first_link_authority(
                writer, self.scope["workspace_scope"]
            )
            self.check()
            store = NotesFirstLinkStore(writer, check_scope=self.check)
            state = store.start(revision)
            if state.server_owner_user_id != selected["purge_scope"]["owner_id"]:
                store.bind_server_owner(state, selected["purge_scope"]["owner_id"])
            return writer, revision, admit


def _source(service, db, scope, expected_target=None):
    return product_source(
        service, db, scope, expected_target, source_type=_NativeSource
    )


def _blocked_preview(error: Exception) -> dict:
    return dict(
        enabled=False,
        can_enable=False,
        pending_count=0,
        local_count=0,
        trashed_count=0,
        reason=_reason(error),
        target=None,
    )


def preview(service: ServerSyncService, db: CharactersRAGDB, scope: dict) -> dict:
    """Inspect the selected local product without fetching or staging content."""
    try:
        with (
            _source(service, db, scope) as source,
            operation_owned_connection(db, read_only=True),
        ):
            return source.preview()
    except _ERRORS as error:
        return _blocked_preview(error)


def list_enrolled_trash(
    service: ServerSyncService,
    db: CharactersRAGDB,
    scope: dict,
    *,
    limit: int,
    offset: int,
    expected_target: tuple | None = None,
) -> dict | None:
    """Read one metadata-only Trash page from the authenticated home replica."""
    if (
        type(limit) is not int
        or not 0 <= limit <= 100
        or type(offset) is not int
        or not 0 <= offset <= 2**63 - 1
    ):
        return None
    try:
        with (
            _source(service, db, scope, expected_target) as source,
            operation_owned_connection(db, read_only=True),
        ):
            if source.selection is None:
                return None
            service._enforce("notes.list.server")
            source.require_proof()
            with (
                source.provider.sync_client_for_principal(
                    source.server, source.principal
                ),
                db.transaction() as cursor,
            ):
                if getattr(db._local, "notes_restore_gate", None) is not None:
                    return None
                # The row witness disappears after an untracked product rewrite.
                # An unpublished local trash is eligible only with its exact intent.
                eligible = """FROM note_sync_publish_bindings b
                    JOIN note_sync_first_links f USING(binding_id)
                    JOIN note_sync_replica_heads h USING(server_profile_id,authenticated_principal_id,dataset_id)
                    JOIN note_sync_replica_rows r USING(local_note_id)
                    JOIN notes n ON n.id=r.local_note_id
                    WHERE b.server_profile_id=? AND b.authenticated_principal_id=? AND b.dataset_id=?
                      AND b.device_id=? AND b.source_dev=? AND b.source_ino=?
                      AND f.adapter_filter='notes.note:v1' AND f.server_owner_user_id=? AND n.deleted=1
                      AND NOT EXISTS (SELECT 1 FROM note_sync_first_link_changes j
                          WHERE j.binding_id=b.binding_id AND j.local_note_id=n.id AND j.operation='unverified')
                      AND ((h.synced_local_version=n.version AND h.deleted=1) OR EXISTS (
                          SELECT 1 FROM note_sync_publish_intents i WHERE i.binding_id=b.binding_id
                          AND i.local_note_id=n.id AND i.local_version=n.version AND i.operation='trash'
                          AND i.blocked_reason IS NULL))"""
                params = (
                    source.server,
                    source.principal,
                    source.selection["dataset_id"],
                    source.device,
                    *source.product_id,
                    source.selection["purge_scope"]["owner_id"],
                )
                total = cursor.execute(
                    "SELECT count(*) " + eligible, params
                ).fetchone()[0]
                rows = cursor.execute(
                    "SELECT n.id,n.title,n.last_modified,n.version "
                    + eligible
                    + " ORDER BY n.last_modified DESC,n.rowid DESC LIMIT ? OFFSET ?",
                    (*params, limit, offset),
                ).fetchall()
                source.check()
                service._enforce("notes.list.server")
            return {
                "items": [dict(row) for row in rows],
                "total": total,
                "target": source.target,
            }
    except _ERRORS:
        return None


def reattach(service: ServerSyncService, db: CharactersRAGDB, scope: dict) -> bool:
    """Reopen transactional editor capture for a previously selected physical owner."""
    try:
        with _source(service, db, scope) as source, operation_owned_connection(db):
            if source.selection is None:
                return False
            source.require_proof()
            source.attach()
            return True
    except _ERRORS:
        return False


async def enable(
    service: ServerSyncService,
    db: CharactersRAGDB,
    scope: dict,
    *,
    expected_target: tuple | None = None,
) -> dict:
    """Negotiate the home and bind native Notes to the explicitly selected product."""
    try:
        with _source(service, db, scope, expected_target) as source:
            selected = await source.negotiate(enable=True)
            if source.selection is None:
                source.check()
                if not source.state.select_manual_database_notes(
                    **scope,
                    device_id=source.device,
                    dataset_id=source.profile["dataset_id"],
                    enrollment_revision=source.profile["updated_at"],
                    selection=selected,
                    authorize=lambda: source.authorize_selection(
                        selected["dataset_id"]
                    ),
                ):
                    raise _Blocked("source_unavailable")
                source.selection = selected
            source.check()
            source.attach()
            return source.preview()
    except _ERRORS as error:
        return _blocked_preview(error)


async def run(
    service: ServerSyncService,
    db: CharactersRAGDB,
    scope: dict,
    *,
    expected_target: tuple | None = None,
    page_size: int,
    max_pages: int,
) -> NotesFirstLinkResult:
    """Run one bounded Notes reconciliation under the selected account and storage leases."""
    try:
        with _source(service, db, scope, expected_target) as source:
            if source.selection is None:
                raise _Blocked("notes_not_enabled")
            await source.negotiate(enable=False)
            writer, revision, admit = source.attach()
            purges = notes_purge_sync.NotesPurgeSync(
                writer,
                state_repository=source.state,
                workspace_scope=scope["workspace_scope"],
                admit=admit,
                recovery_scope=source.selection["purge_scope"],
            )
            result = await run_notes_first_link(
                writer,
                enrollment_revision=revision,
                admit=admit,
                page_size=page_size,
                max_pages=max_pages,
                reconcile_deletions=purges.reconcile,
            )
            source.check()
            return result
    except _ERRORS as error:
        return NotesFirstLinkResult("capture", reason=_reason(error))
