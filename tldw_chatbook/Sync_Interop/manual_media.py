"""Select and exchange one native Media library with its enrolled personal home."""

from __future__ import annotations

import hashlib
import json
import sqlite3

from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase
from tldw_chatbook.runtime_policy.types import PolicyDeniedError
from tldw_chatbook.tldw_api.exceptions import TLDWAPIError
from tldw_chatbook.tldw_api.sync_schemas import SyncV2ProfileBootstrapRequest

from .manual_product_source import (
    NativeProductSource,
    _Blocked,
    _default_dataset,
    _device_matches,
    _source,
    reservation_feature,
)
from .notes_first_link import api_block_reason

FEATURE = "media_managed_originals_v1"
_ERRORS = (
    OSError,
    ValueError,
    sqlite3.Error,
    PolicyDeniedError,
    TLDWAPIError,
    RecoveryRequired,
)
_MESSAGES = {
    "server_upgrade_required": "This home can exchange Media metadata only. File sync requires managed originals and enabled blob storage.",
    "scope_ineligible": "Select the enrolled personal home in the Default workspace.",
    "storage_changed": "The selected Media library or enrollment changed. Choose Preview manual sync to check your selection.",
    "server_unavailable": "The home could not confirm Media sync. Check the connection, then choose Preview manual sync before retrying.",
    "permission_denied": "Check your account and Media access on the home before retrying.",
    "quota_exceeded": "The home reached a storage or request limit. Check its limits before retrying.",
    "source_unavailable": "The Media library or its enrolled account is unavailable.",
    "device_revoked": "This device needs to enroll again.",
    "enrollment_required": "Enroll this device and enable Media file sync in Settings.",
    "media_review": "Some Media records need review. Their originals stay with their owners.",
    "media_incomplete": "Some Media records have no verified managed original.",
}


def media_owner_scope(server: str, principal: str, dataset: str) -> str:
    """Identify the native Media library bound to this authenticated home."""
    return hashlib.sha256(json.dumps([server, principal, dataset], separators=(",", ":")).encode()).hexdigest()


def reason_message(reason: str) -> str:
    return _MESSAGES.get(
        reason, "The home could not verify the Media file transfer. Retry to continue."
    )


def _reason(error: Exception) -> str:
    if isinstance(error, _Blocked):
        return error.args[0]
    if isinstance(error, TLDWAPIError):
        return api_block_reason(error)
    return "source_unavailable"


class _MediaSource(NativeProductSource):
    selection_key = "manual_media"
    # Media is separately admitted to the existing personal dataset on explicit selection.
    domains = ()
    database_type = MediaDatabase
    owner_key = "db.media.primary"
    runtime_guard = "manual_media_scope_is_current"

    def validate_profile(self) -> None:
        if self.selection:
            if self.selection.get("domains") != [
                "media.item"
            ] or not self.selection.get("server_owner_user_id"):
                raise _Blocked("source_unavailable")
        elif (
            self.profile["capabilities"].get("compatibility_flags", {}).get(FEATURE)
            is not True
        ):
            raise _Blocked("server_upgrade_required")

    def authorize(self) -> None:
        self.check_runtime()
        self.require_server()

    def check_transfer(self) -> None:
        self.check()
        self.require_server()

    async def negotiate(self, client, *, enabling: bool) -> dict:
        from .media_originals import probe_media_originals

        self.check_transfer()
        profile = await client.get_sync_v2_profile(device_id=self.device)
        self.check_transfer()
        _device_matches(profile, self.device)
        if enabling and not profile.profile_bootstrapped and profile.dataset is None:
            reservation = reservation_feature(profile.capabilities.compatibility_flags)
            if reservation is None:
                raise _Blocked("server_upgrade_required")
            self.service._enforce("sync.v2.dry_run.server")
            profile = await client.bootstrap_sync_v2_profile(
                SyncV2ProfileBootstrapRequest(device_id=self.device, requested_domains=[], client_instance={reservation: True})
            )
            self.check_transfer()
        dataset = _default_dataset(profile, self.device, ()).dataset_id
        selected = dict(
            adapter_version=1,
            domains=["media.item"],
            dataset_id=dataset,
            device_id=self.device,
            server_owner_user_id=profile.user_id,
            source_identity=list(self.product_id),
            state_identity=list(self.state_id),
            storage_generation=self.storage_generation,
            enrollment_revision=self.profile["updated_at"],
            enrolled_dataset_id=self.profile["dataset_id"],
            credential_binding=self.credential_binding,
        )
        if self.selection is not None and self.selection != selected:
            raise _Blocked("scope_ineligible")
        if not await probe_media_originals(
            client, dataset_id=dataset, device_id=self.device, enabling=enabling
        ):
            raise _Blocked("server_upgrade_required")
        self.check_transfer()
        return selected


def preview(service, db, scope: dict) -> dict:
    """Describe local readiness without contacting the home or transferring bytes."""
    try:
        with _source(service, db, scope, source_type=_MediaSource) as source:
            source.require_server()
            return dict(
                media_enabled=bool(source.selection),
                can_enable_media=not source.selection,
                media_target=source.target,
            )
    except _ERRORS as error:
        return {"media_reason": _reason(error)}


async def exchange(service, db, scope: dict, target: tuple, *, enabling: bool) -> dict:
    """Bind or run exactly the Media owner confirmed in Settings."""
    from .media_originals import sync_media_originals

    try:
        if target is None:
            raise _Blocked("source_unavailable")
        with _source(service, db, scope, target, source_type=_MediaSource) as source:
            if not enabling and not source.selection:
                raise _Blocked("enrollment_required")
            source.check_transfer()
            with source.provider.sync_client_for_principal(
                source.server, source.principal
            ) as client:
                selected = await source.negotiate(client, enabling=enabling)
                if enabling:
                    if (
                        source.selection is None
                        and not source.state.select_manual_product(
                            **scope,
                            product=source.selection_key,
                            device_id=source.device,
                            dataset_id=source.profile["dataset_id"],
                            enrollment_revision=source.profile["updated_at"],
                            selection=selected,
                            authorize=source.authorize,
                        )
                    ):
                        raise _Blocked("source_unavailable")
                    return {"enabled": True, "target": source.target_for(selected)}
                owner_scope = media_owner_scope(source.server, source.principal, selected["dataset_id"])
                progress = await sync_media_originals(
                    client,
                    db=db,
                    scope=owner_scope,
                    dataset_id=selected["dataset_id"],
                    device_id=source.device,
                    check=source.check_transfer,
                )
                source.check_transfer()
                return progress
    except _ERRORS as error:
        return {"reason": _reason(error)}
