"""Manual Sync v2 preview and explicit execution control."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, Mapping, MutableMapping, Sequence

from tldw_chatbook.Backup_Recovery.runtime_producer_lifetime import (
    ProducerLifetime,
    producer_call,
)
from tldw_chatbook.Sync_Interop.conflict_review import (
    SyncV2ConflictReviewItem,
    SyncV2ConflictReviewService,
)
from tldw_chatbook.Sync_Interop.sync_state import (
    NOTES_ORGANIZATION_DOMAINS,
    SERVER_TRUSTED_SYNC_POLICY,
    is_local_first_sync_profile_mode,
)

if TYPE_CHECKING:
    from .native_review import Decision, NativeReview
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
    from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase

ManualSyncStatus = Literal[
    "ready",
    "empty",
    "preview-only",
    "setup",
    "blocked",
    "success",
    "partial-failure",
    "conflict",
    "failed",
]

DEFAULT_MANUAL_SYNC_DOMAINS: tuple[str, ...] = ("notes", "chat")

_NOTES_PHASES = {
    "capture": "recording the home's existing Notes",
    "remote": "applying changes from the home",
    "local": "checking the local library",
    "publish": "sending local changes",
    "catch_up": "checking for later changes",
    "recapture": "checking the home's inventory again",
    "complete": "complete",
}

_NOTES_REASON_COPY = {
    "domain_ineligible": "This selection covers Database Notes only.",
    "scope_ineligible": "Select the enrolled account and its Default workspace.",
    "enrollment_required": "Enroll the active home account in Manual Sync.",
    "server_upgrade_required": "The home needs a compatible Database Notes sync version.",
    "replica_proof_unavailable": "Restore access to this device's enrollment credential.",
    "source_unavailable": "The local Notes library or its enrollment is unavailable.",
    "storage_changed": "The selected Notes library or enrollment changed. Preview it again.",
    "permission_denied": "The current account or runtime policy denied Notes sync.",
    "device_revoked": "The home has revoked this device's enrollment.",
    "quota_exceeded": "The home has reached its Notes sync quota.",
    "server_unavailable": "The home could not be reached or verified.",
    "notes_purge_recovery_unavailable": "The home deletion ledger must be available before Notes can sync.",
    "notes_purge_cleanup_pending": "The home has deletion cleanup pending.",
    "notes_not_enabled": "Enable Database Notes for this account before running sync.",
    "missing_note_dependency": "A linked record must be available before this Note can sync.",
    "note_link_mapping_required": "A linked record needs review before this Note can sync.",
    "note_organization_pending": "A Note has an unresolved organization change.",
    "note_identity_collision": "A local and a home Note share an ID and need review.",
    "note_source_unverified": "A local change was made without a verified enrollment and needs review.",
    "note_local_edit": "A local edit conflicts with a home change.",
    "note_retained_trash_requires_review": "A retained local Trash entry needs review.",
    "server_notes_require_review": "The home Notes inventory needs review.",
    "local_publication_requires_review": "An outgoing Notes change needs review.",
    "publication_unavailable": "The home has not confirmed an outgoing Notes change.",
    "checkpoint_changed": "Another run advanced the Notes checkpoint. Run again to continue.",
    "notes_history_unavailable": "The home Notes change history is unavailable.",
    "notes_history_blocked": "The home could not supply a complete Notes change history.",
    "note_local_trash_collision": "Local Trash and the home have conflicting changes. Review the Note.",
    "note_owner_diverged": "A local Note differs from its last verified version and needs review.",
    "note_owner_mismatch": "A different local library owns this Note.",
    "note_owner_missing": "A previously synchronized Note is missing from the local library.",
    "note_reserved_for_publication": "A local change to this Note is awaiting confirmation.",
    "note_local_purge_pending": "A local permanent deletion is awaiting confirmation.",
    "note_purge_confirmation_pending": "A permanent deletion is awaiting confirmation.",
    "note_first_link_purged": "A permanent deletion prevents replay of this Note.",
    "note_head_mismatch": "A Note's version differs from its last verified change.",
    "note_receipt_mismatch": "A home change differs from the saved local receipt.",
    "note_server_apply_unconfirmed": "The home has not confirmed the Note change.",
    "notes_inventory_mismatch": "The local and home Notes inventories still differ.",
    "unsupported_note_payload": "A local Note uses an unsupported format. Check its title and contents in Library before retrying.",
    "unsupported_note_dependencies": "A home Note uses linked records this version cannot sync. Check for a compatible update.",
    "unsupported_note_envelope": "A home Note uses an unsupported sync format. Check that Chatbook and the home are compatible.",
    "invalid_notes_payload": "The home returned a Note with an invalid format. Check the Note on the home.",
    "note_payload_hash_mismatch": "A home Note failed its content integrity check. Verify the home copy before retrying.",
    "note_scope_mismatch": "A change belongs to a different Notes library. Check the selected home.",
    "missing_note_head": "The home supplied an incomplete Note version. Check the home history.",
    "invalid_note_source_head": "The recorded home version of a Note could not be verified. Check the home history.",
    "invalid_note_operation": "The home returned an invalid Note change. Check the home history.",
    "invalid_note_restore": "The home returned an invalid Note restore. Check its Trash history.",
    "invalid_capture_page": "The home returned an invalid Notes inventory page. Check the home and retry.",
    "invalid_inventory": "The home returned inconsistent Notes inventory counts. Check the home and retry.",
    "invalid_notes_history_page": "The home returned an invalid page of Notes history. Check the home and retry.",
    "inventory_scope_mismatch": "The home returned an inventory for another enrollment.",
    "frontier_regressed": "The home returned an older Notes checkpoint.",
}

_NOTES_REVIEW_REASONS = {
    "local_publication_requires_review",
    "missing_note_dependency",
    "note_identity_collision",
    "note_link_mapping_required",
    "note_local_edit",
    "note_retained_trash_requires_review",
    "note_source_unverified",
    "server_notes_require_review",
    "note_local_trash_collision",
    "note_owner_diverged",
}


def _automatic_target(
    profile: Mapping[str, Any] | None,
    product: Literal["database_notes", "chat", "media"],
) -> tuple[bytes] | None:
    """Accept only an explicit grant bound to the opaque native owner target."""
    metadata = (profile or {}).get("dry_run_metadata") or {}
    token = metadata.get(f"automatic_{product}")
    if not isinstance(token, str) or len(token) != 64:
        return None
    try:
        digest = bytes.fromhex(token)
    except ValueError:
        return None
    return (digest,) if digest.hex() == token else None


def _notes_reason(value: object) -> str:
    """Keep untrusted server details, object IDs and exception text out of Settings."""
    return (
        value
        if isinstance(value, str) and value in _NOTES_REASON_COPY
        else "source_unavailable"
    )


@dataclass(frozen=True, slots=True)
class ManualSyncPreview:
    """User-facing state shown before a manual Sync v2 mutation is allowed."""

    status: ManualSyncStatus
    can_run: bool
    pending_total: int
    pending_by_domain: dict[str, int]
    user_message: str
    profile: Mapping[str, Any] | None = field(default=None, repr=False)
    can_enable_notes: bool = False
    notes_enabled: bool = False
    can_prepare_notes_organization: bool = False
    notes_target: tuple | None = field(default=None, repr=False)
    notes_reason: str | None = None
    automatic_notes_target: tuple[bytes] | None = field(default=None, repr=False)
    automatic_notes_result: str | None = None
    automatic_chat_target: tuple[bytes] | None = field(default=None, repr=False)
    automatic_chat_result: str | None = None
    can_enable_chat: bool = False
    chat_enabled: bool = False
    chat_target: tuple | None = field(default=None, repr=False)
    chat_reason: str | None = None
    chat_hold: str | None = None
    can_enable_chat_attachments: bool = False
    chat_attachments_enabled: bool = False
    can_enable_media: bool = False
    media_enabled: bool = False
    media_target: tuple | None = field(default=None, repr=False)
    media_reason: str | None = None
    automatic_media_target: tuple[bytes] | None = field(default=None, repr=False)
    automatic_media_result: str | None = None

    @property
    def profile_target(self) -> tuple:
        """Identify the enrollment shown in a legacy sync or organization confirmation."""
        profile = self.profile or {}
        return (
            profile.get("profile_mode"),
            profile.get("dataset_id"),
            profile.get("device_id"),
            profile.get("updated_at"),
            self.notes_target,
        )


@dataclass(frozen=True, slots=True)
class ManualSyncRunResult:
    """User-facing state after an explicit manual sync run."""

    status: ManualSyncStatus
    user_message: str
    summary: dict[str, Any]
    preview: ManualSyncPreview
    conflict_reviews: tuple[SyncV2ConflictReviewItem, ...] = ()


class ManualSyncControlService:
    """Manage explicit Sync v2 actions and approved recurring product transfers."""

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
        state_repository: Any,
        local_first_sync_service: Any,
        dataset_keys: MutableMapping[str, bytes] | None = None,
        default_domains: Sequence[str] = DEFAULT_MANUAL_SYNC_DOMAINS,
        notes_organization_sync_service: Any | None = None,
        notes_repository: Any | None = None,
        notes_database_getter: Callable[[], CharactersRAGDB | None] | None = None,
        media_database_getter: Callable[[], MediaDatabase | None] | None = None,
        notes_scope_getter: Callable[[], dict[str, str | None] | None] | None = None,
    ) -> None:
        """Initialize the manual sync control service.

        Args:
            state_repository: Repository used to read Sync v2 profile and outbox state.
            local_first_sync_service: Service that executes the explicit Sync v2 run.
            dataset_keys: Shared mutable dataset-key cache. This reference is retained so
                dynamically loaded keys are visible to manual sync previews and runs.
            default_domains: Sync domains included when the caller does not override them.
            notes_database_getter: Resolve the active product database at operation time.
            media_database_getter: Resolve the active Library Media owner.
            notes_scope_getter: Resolve the current Server account and workspace.

        Returns:
            None.

        Raises:
            None.
        """

        self._producer_lifetime = ProducerLifetime()
        self.state_repository = state_repository
        self.local_first_sync_service = local_first_sync_service
        self.dataset_keys = dataset_keys if dataset_keys is not None else {}
        self.default_domains = tuple(default_domains)
        self.notes_organization_sync_service = notes_organization_sync_service
        self.notes_repository = notes_repository
        self.notes_database_getter = notes_database_getter
        self.media_database_getter = media_database_getter
        self.notes_scope_getter = notes_scope_getter
        self._media_run_lock = asyncio.Lock()
        self._automatic_media_last: tuple[tuple, str] | None = None
        self._chat_run_lock = asyncio.Lock()
        self._automatic_chat_last: tuple[tuple, str] | None = None
        self._notes_run_lock = asyncio.Lock()
        self._automatic_notes_last: tuple[tuple, str] | None = None

    @producer_call
    async def review_native(
        self,
        family: Literal["notes", "chat", "media"],
        expected_target: tuple,
        *,
        decision: Decision | None = None,
        **scope,
    ) -> NativeReview | None:
        """Inspect or confirm one comparison under the same lock as manual and automatic sync."""
        from .native_review import review_chat, review_media, review_notes

        lock, getter, review = {
            "notes": (self._notes_run_lock, self.notes_database_getter, review_notes),
            "chat": (self._chat_run_lock, self.notes_database_getter, review_chat),
            "media": (self._media_run_lock, self.media_database_getter, review_media),
        }[family]
        async with lock:
            if not expected_target or not getter:
                raise ValueError("Select an enrolled library")
            result = await review(
                self.local_first_sync_service.server_service,
                getter(),
                scope,
                expected_target,
                decision,
            )
            if decision is not None and result is None:
                raise ValueError("The pending review changed")
            return result

    @producer_call
    async def list_enrolled_notes_trash(
        self, *, limit: int, offset: int
    ) -> Mapping[str, Any] | None:
        """Read one page of Trash through the selected home and native owner."""
        from ..Workspaces.models import DEFAULT_WORKSPACE_ID

        if self.notes_scope_getter is None or self.notes_database_getter is None:
            return None

        def read_page():
            scope = self.notes_scope_getter()
            db = self.notes_database_getter()
            if (
                scope is None
                or db is None
                or not scope["authenticated_principal_id"]
                or scope["workspace_scope"] not in (None, DEFAULT_WORKSPACE_ID)
            ):
                return None
            profile = self.state_repository.get_sync_v2_profile_state(**scope) or {}
            if not (profile.get("dry_run_metadata") or {}).get("manual_database_notes"):
                return None
            server = self.local_first_sync_service.server_service
            page = server.list_enrolled_database_notes_trash(
                db, **scope, limit=limit, offset=offset
            )
            if (
                db is self.notes_database_getter()
                and scope == self.notes_scope_getter()
            ):
                return page
            return None

        try:
            from tldw_chatbook.Backup_Recovery.participants import (
                run_finite_local_worker,
            )

            return await asyncio.to_thread(run_finite_local_worker, read_page)
        except Exception:
            return None

    def preview(
        self,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None = None,
        workspace_scope: str | None = None,
        domains: Sequence[str] | None = None,
        require_database_notes: bool = False,
    ) -> ManualSyncPreview:
        """Return local-only manual sync readiness and pending outbox counts.

        This method must not call server transport or drain the durable outbox.

        Args:
            server_profile_id: Stable identifier for the configured server profile.
            authenticated_principal_id: Optional authenticated user or account scope.
            workspace_scope: Optional workspace scope for workspace-specific datasets.
            domains: Optional filter for legacy profiles. Enrolled Database Notes uses notes.note.
            require_database_notes: Restrict the preview to the native Database Notes selection.

        Returns:
            Manual sync readiness, pending counts, and user-facing copy.

        Raises:
            None.
        """

        scope = dict(
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
        )
        try:
            profile = self.state_repository.get_sync_v2_profile_state(**scope)
        except Exception:
            return self._notes_blocked("source_unavailable")
        if profile is None:
            return self._blocked("No Sync v2 server profile is configured.")
        if not is_local_first_sync_profile_mode(profile.get("profile_mode")):
            return self._blocked(
                "Manual Sync v2 requires a local-first sync profile.", profile
            )

        dataset_id = str(profile.get("dataset_id") or "").strip()
        device_id = str(profile.get("device_id") or "").strip()
        if not dataset_id or not device_id:
            return self._blocked(
                "Manual Sync v2 requires dataset and device identity.", profile
            )
        enrollment = profile.get("dry_run_metadata") or {}
        preview_only = (
            enrollment.get("enrollment_only") is True
            and enrollment.get("encryption_policy") == SERVER_TRUSTED_SYNC_POLICY
        )
        organization_supported = self._can_prepare_notes_organization(
            profile, enrollment
        )
        # Enrollment authorizes metadata only. Database Notes uses its native
        # publication and receipt store even when legacy keys or a mirror exist.
        if self._uses_native_notes(enrollment):
            if domains is not None and set(domains) != {"notes.note"}:
                return self._notes_blocked("domain_ineligible", profile=profile)
            owner = getattr(self.local_first_sync_service, "server_service", None)
            db = None
            try:
                db = (
                    self.notes_database_getter()
                    if self.notes_database_getter is not None
                    else None
                )
                info = owner.preview_manual_database_notes(db, **scope)
            except Exception:
                info = {"reason": "source_unavailable"}
            try:
                can_prepare = (
                    organization_supported
                    and not self.notes_organization_sync_service.notes_organization_ready(
                        server_profile_id=server_profile_id, dataset_id=dataset_id
                    )
                )
            except Exception:
                can_prepare = False
            preview = self._notes_preview(info, profile, bool(can_prepare))
            target = _automatic_target(profile, "database_notes")
            if target is not None:
                last = self._automatic_notes_last
                preview = replace(
                    preview,
                    automatic_notes_target=target,
                    automatic_notes_result=last[1]
                    if last and last[0] == target == preview.notes_target
                    else None,
                )
            if domains is None and self.media_database_getter:
                from . import manual_media

                capabilities = profile.get("capabilities") or {}
                if "manual_media" in enrollment or capabilities.get("compatibility_flags", {}).get(manual_media.FEATURE) is True:
                    media = manual_media.preview(owner, self.media_database_getter(), scope)
                    if media.get("media_reason") and "manual_media" in enrollment:
                        media["media_enabled"] = True
                    target = _automatic_target(profile, "media")
                    last = self._automatic_media_last
                    preview = replace(
                        preview,
                        **media,
                        automatic_media_target=target,
                        automatic_media_result=last[1]
                        if last and last[0] == target == media.get("media_target")
                        else None,
                    )
                elif "media.item" in capabilities.get("domains", ()):
                    preview = replace(preview, media_reason="server_upgrade_required")
            if (
                domains is None
                and self.notes_database_getter
                and (
                    "manual_chat" in enrollment
                    or (profile.get("capabilities") or {})
                    .get("compatibility_flags", {})
                    .get("chat_first_link_capture_v1")
                    is True
                )
            ):
                from . import manual_chat

                chat = manual_chat.preview(owner, db, scope)
                if chat.get("chat_reason") and "manual_chat" in enrollment:
                    chat["chat_enabled"] = True
                target = _automatic_target(profile, "chat")
                last = self._automatic_chat_last
                return replace(
                    preview,
                    **chat,
                    automatic_chat_target=target,
                    automatic_chat_result=last[1]
                    if last and last[0] == target == chat.get("chat_target")
                    else None,
                )
            if domains is None and {"chat.conversation", "chat.message"}.issubset(
                enrollment.get("domains", ())
            ):
                return replace(preview, chat_reason="server_upgrade_required")
            return preview
        if require_database_notes:
            return self._notes_blocked("notes_not_enabled", profile=profile)
        selected_domains = self._domains(domains)
        can_run = False
        if preview_only:
            selected_domains = tuple(enrollment.get("domains") or ())
        elif dataset_id not in self.dataset_keys:
            if not organization_supported:
                return self._blocked(
                    "Manual Sync v2 is blocked because the dataset key is unavailable.",
                    profile,
                )
        elif getattr(self.local_first_sync_service, "local_store", None) is None:
            if not organization_supported:
                return self._blocked(
                    "Manual Sync v2 is blocked because the local apply store is unavailable.",
                    profile,
                )
        else:
            can_run = True

        entries = self.state_repository.list_pending_sync_v2_outbox_envelopes(
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
            dataset_id=dataset_id,
            domains=list(selected_domains),
        )
        pending_by_domain = {domain: 0 for domain in selected_domains}
        for entry in entries:
            domain = str(entry.get("domain") or "")
            if domain in pending_by_domain:
                pending_by_domain[domain] += 1
        pending_by_domain = {
            domain: count for domain, count in pending_by_domain.items() if count > 0
        }
        pending_total = sum(pending_by_domain.values())
        if not can_run:
            organization_ready = (
                organization_supported
                and self.notes_organization_sync_service.notes_organization_ready(
                    server_profile_id=server_profile_id, dataset_id=dataset_id
                )
            )
            can_prepare = organization_supported and not organization_ready
            readiness_copy = "Running sync is unavailable for this profile."
            if can_prepare:
                readiness_copy = "Notes organization setup is available."
            elif organization_ready:
                readiness_copy = "Notes organization is ready. Running Notes and Chat sync is unavailable."
            pending_copy = (
                f"{pending_total} pending outgoing changes"
                if pending_total
                else "no pending outgoing changes"
            )
            return ManualSyncPreview(
                status="setup" if can_prepare else "preview-only",
                can_run=False,
                pending_total=pending_total,
                pending_by_domain=pending_by_domain,
                user_message=(
                    f"Manual Sync is enrolled with {pending_copy}. {readiness_copy}"
                ),
                profile=profile,
                can_prepare_notes_organization=can_prepare,
            )
        if pending_total == 0:
            return ManualSyncPreview(
                status="empty",
                can_run=True,
                pending_total=0,
                pending_by_domain={},
                user_message="Manual Sync preview: no pending Notes or Chat changes; pull can still check for server updates.",
                profile=profile,
            )
        domain_copy = ", ".join(
            f"{domain}: {count}" for domain, count in pending_by_domain.items()
        )
        return ManualSyncPreview(
            status="ready",
            can_run=True,
            pending_total=pending_total,
            pending_by_domain=pending_by_domain,
            user_message=f"Manual Sync preview: {pending_total} pending outgoing changes ({domain_copy}).",
            profile=profile,
        )

    def _uses_native_notes(self, enrollment: Mapping[str, Any]) -> bool:
        return "manual_database_notes" in enrollment or (
            self.notes_database_getter is not None
            and enrollment.get("enrollment_only") is True
        )

    @staticmethod
    def _notes_preview(
        info: Mapping[str, Any], profile: Mapping[str, Any], can_prepare: bool
    ) -> ManualSyncPreview:
        pending = info.get("pending_count", 0)
        local = info.get("local_count", 0)
        trashed = info.get("trashed_count", 0)
        reason = _notes_reason(info["reason"]) if info.get("reason") else None
        enabled = info.get("enabled") is True
        can_enable = info.get("can_enable") is True and reason is None
        can_run = enabled and reason is None
        if reason:
            status, readiness = "blocked", _NOTES_REASON_COPY[reason]
        elif enabled:
            status, readiness = (
                ("ready" if pending else "empty"),
                "Database Notes sync is enabled.",
            )
        else:
            status = "setup" if can_prepare else "preview-only"
            readiness = "You can enable Database Notes for the home's default personal Notes library."
        coverage = (
            f"Database Notes only. {local} local {'Note' if local == 1 else 'Notes'} including {trashed} in Trash. "
            f"{pending} awaiting sync."
            if info.get("target") is not None
            else "Local Database Notes counts are unavailable."
        )
        return ManualSyncPreview(
            status=status,
            can_run=can_run,
            pending_total=pending,
            pending_by_domain={"notes.note": pending} if pending else {},
            user_message=f"{readiness} {coverage}",
            profile=profile,
            can_enable_notes=can_enable,
            notes_enabled=enabled,
            can_prepare_notes_organization=can_prepare,
            notes_target=info.get("target"),
            notes_reason=reason,
        )

    def _notes_blocked(
        self,
        reason: str,
        *,
        preview: ManualSyncPreview | None = None,
        profile: Mapping[str, Any] | None = None,
    ) -> ManualSyncPreview:
        message = _NOTES_REASON_COPY[reason]
        return replace(
            preview or self._blocked(message, profile),
            status="blocked",
            can_run=False,
            can_enable_notes=False,
            user_message=message,
            notes_reason=reason,
        )

    @producer_call
    async def enable_notes(
        self,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None = None,
        workspace_scope: str | None = None,
        expected_notes_target: tuple | None = None,
    ) -> ManualSyncPreview:
        """Record an explicit Database Notes selection for the previewed product owner."""
        scope = dict(
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
        )
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker

        preview = await asyncio.to_thread(
            run_finite_local_worker,
            self.preview,
            **scope,
            require_database_notes=True,
        )
        if (
            not preview.notes_reason
            and expected_notes_target is not None
            and expected_notes_target != preview.notes_target
        ):
            return self._notes_blocked("storage_changed", preview=preview)
        if not preview.can_enable_notes:
            return preview
        try:
            info = await self.local_first_sync_service.server_service.enable_manual_database_notes(
                self.notes_database_getter(),
                **scope,
                expected_target=preview.notes_target,
            )
        except PermissionError:
            return self._notes_blocked("permission_denied", preview=preview)
        except Exception:
            return self._notes_blocked("source_unavailable", preview=preview)
        if info.get("reason"):
            return self._notes_blocked(_notes_reason(info["reason"]), preview=preview)
        return await asyncio.to_thread(run_finite_local_worker, self.preview, **scope)

    @producer_call
    async def enable_chat(
        self, *, expected_chat_target: tuple, include_attachments: bool = False, **scope
    ) -> ManualSyncPreview:
        """Record the user's Chat selection for the account shown in Settings."""
        from . import manual_chat

        async with self._chat_run_lock:
            reason = await manual_chat.enable(
                self.local_first_sync_service.server_service,
                self.notes_database_getter(),
                scope,
                expected_chat_target,
                **({"include_attachments": True} if include_attachments else {}),
            )
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker

        preview = await asyncio.to_thread(run_finite_local_worker, self.preview, **scope)
        if reason:
            return replace(
                preview,
                status="blocked",
                chat_reason=reason,
                user_message=manual_chat.reason_message(reason),
            )
        return replace(
            preview,
            status="ready",
            user_message=("Chat attachments are included. Use Sync Chat now to exchange files."
                          if include_attachments else
                          "Chat sync is enabled. Use Sync Chat now to exchange conversations and messages."),
        )

    @producer_call
    async def run_chat(
        self, *, expected_chat_target: tuple, **scope
    ) -> ManualSyncRunResult:
        """Send and receive only the confirmed native Chat library."""
        async with self._chat_run_lock:
            status, message, progress = await self._exchange_chat(
                scope, expected_chat_target, automatic=False
            )
            from tldw_chatbook.Backup_Recovery.participants import (
                run_finite_local_worker,
            )

            preview = await asyncio.to_thread(
                run_finite_local_worker, self.preview, **scope
            )
            return ManualSyncRunResult(status, message, progress, preview)

    async def _exchange_chat(
        self, scope: dict, expected_chat_target: tuple, *, automatic: bool
    ) -> tuple[ManualSyncStatus, str, dict]:
        from . import manual_chat

        progress = await manual_chat.run(
            self.local_first_sync_service.server_service,
            self.notes_database_getter(),
            scope,
            expected_chat_target,
        )
        reason = progress.get("reason")
        status = "blocked" if reason else "success" if progress["complete"] else "ready"
        message = (
            manual_chat.reason_message(reason)
            if reason
            else (
                "Chat is up to date."
                if progress["complete"]
                else "More Chat history remains. Sync will continue automatically."
                if automatic
                else "Run Sync Chat now to continue."
            )
        )
        counts = f"Sent {progress['sent']}. Received {progress['received']}."
        return status, f"{message} {counts}", progress

    @producer_call
    async def enable_media(self, *, expected_media_target: tuple, **scope) -> ManualSyncPreview:
        """Select the verified Media owner for this device without exchanging originals."""
        from . import manual_media

        async with self._media_run_lock:
            progress = await self._exchange_media(
                scope, expected_media_target, enabling=True
            )
            from tldw_chatbook.Backup_Recovery.participants import (
                run_finite_local_worker,
            )

            preview = await asyncio.to_thread(
                run_finite_local_worker, self.preview, **scope
            )
        # Selection changes the target. Compare with the committed selection,
        # not the pre-consent target or another account's successful preview.
        reason = progress.get("reason") or preview.media_reason
        if not reason:
            if (
                progress.get("enabled") is not True
                or not preview.media_enabled
                or not preview.media_target
                or not progress.get("target")
            ):
                reason = "source_unavailable"
            elif progress["target"] != preview.media_target:
                reason = "storage_changed"
        if reason:
            return replace(
                preview,
                status="blocked",
                user_message=manual_media.reason_message(reason),
                media_reason=reason,
            )
        return replace(
            preview,
            status="ready",
            user_message="Media file sync is enabled. Use Sync Media files now to exchange originals.",
        )

    async def _exchange_media(
        self, scope: dict, target: tuple, *, enabling: bool
    ) -> dict:
        from . import manual_media

        return await manual_media.exchange(
            getattr(self.local_first_sync_service, "server_service", None),
            self.media_database_getter() if self.media_database_getter else None,
            scope,
            target,
            enabling=enabling,
        )

    @staticmethod
    def _media_summary(progress: dict) -> tuple[ManualSyncStatus, str]:
        from . import manual_media

        if reason := progress.get("reason"):
            return "blocked", manual_media.reason_message(reason)
        held, incomplete = progress["held"], progress["incomplete"]
        message = f"Media files sent {progress['pushed']}, received {progress['pulled']}."
        if held or incomplete:
            message += f" Awaiting review {held}. Missing managed originals {incomplete}."
            return "blocked", message
        return "success", message

    @producer_call
    async def run_media(
        self, *, expected_media_target: tuple, **scope
    ) -> ManualSyncRunResult:
        """Exchange registered originals only for the Media library shown in the dialog."""
        async with self._media_run_lock:
            progress = await self._exchange_media(
                scope, expected_media_target, enabling=False
            )
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker

        preview = await asyncio.to_thread(run_finite_local_worker, self.preview, **scope)
        status, message = self._media_summary(progress)
        return ManualSyncRunResult(status, message, progress, preview)

    @producer_call
    async def configure_automatic_media(
        self, *, enabled: bool, expected_media_target: tuple, **scope
    ) -> ManualSyncPreview:
        """Authorize or stop automatic transfers for one enrolled Media library."""
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker

        return await asyncio.to_thread(
            run_finite_local_worker,
            self._configure_automatic,
            "media",
            enabled,
            expected_media_target,
            scope,
        )

    @producer_call
    async def configure_automatic_notes(
        self, *, enabled: bool, expected_notes_target: tuple, **scope
    ) -> ManualSyncPreview:
        """Change recurring Notes consent for the reviewed home."""
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker

        return await asyncio.to_thread(
            run_finite_local_worker,
            self._configure_automatic,
            "database_notes",
            enabled,
            expected_notes_target,
            scope,
        )

    @producer_call
    async def configure_automatic_chat(
        self, *, enabled: bool, expected_chat_target: tuple, **scope
    ) -> ManualSyncPreview:
        """Change recurring Chat consent for the reviewed home and attachment scope."""
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker

        return await asyncio.to_thread(
            run_finite_local_worker,
            self._configure_automatic,
            "chat",
            enabled,
            expected_chat_target,
            scope,
        )

    def _configure_automatic(
        self,
        product: Literal["database_notes", "chat", "media"],
        enabled: bool,
        expected: tuple,
        scope: dict,
    ) -> ManualSyncPreview:
        preview = self.preview(**scope)
        if product == "media":
            active = preview.automatic_media_target
            current = (
                preview.media_target
                if preview.media_enabled and not preview.media_reason
                else None
            )
        elif product == "chat":
            active = preview.automatic_chat_target
            current = (
                preview.chat_target
                if preview.chat_enabled and not preview.chat_reason
                else None
            )
        else:
            active = preview.automatic_notes_target
            current = (
                preview.notes_target
                if preview.notes_enabled and preview.can_run
                else None
            )
        # Withdrawal still works while access to the product owner is paused.
        target = current if enabled else active
        if (
            (enabled and active is not None)
            or target is None
            or target != expected
            or self.notes_scope_getter is None
            or self.notes_scope_getter() != scope
            or not self.state_repository.set_automatic_product(
                preview.profile,
                product=product,
                target=target[0].hex(),
                enabled=enabled,
            )
        ):
            raise ValueError("The selected library changed")
        if product == "media":
            self._automatic_media_last = None
        elif product == "chat":
            self._automatic_chat_last = None
        else:
            self._automatic_notes_last = None
        return self.preview(**scope)

    def _approved_automatic_preview(
        self, product: Literal["database_notes", "chat", "media"]
    ) -> tuple[dict, tuple, ManualSyncPreview | None] | None:
        """Check local approval before resolving credentials or opening either owner."""
        from .sync_state_repository import automatic_profile_reads

        with automatic_profile_reads(self.state_repository):
            return self._inspect_automatic_product(product)

    def _inspect_automatic_product(
        self, product: Literal["database_notes", "chat", "media"]
    ) -> tuple[dict, tuple, ManualSyncPreview | None] | None:
        if (
            self.notes_scope_getter is None
            or not self.state_repository.has_automatic_product(product)
        ):
            return None
        scope = self.notes_scope_getter()
        if not scope or not scope.get("authenticated_principal_id"):
            return None
        profile = self.state_repository.get_sync_v2_profile_state(**scope)
        target = _automatic_target(profile, product)
        if target is None:
            return None
        preview = None
        if product in ("chat", "media"):
            from . import manual_chat, manual_media

            if product == "media":
                inspect, database = manual_media.preview, self.media_database_getter
            else:
                inspect, database = manual_chat.preview, self.notes_database_getter
            if database is None:
                return None
            readiness = inspect(
                self.local_first_sync_service.server_service, database(), scope
            )
            if (
                not readiness.get(f"{product}_enabled")
                or readiness.get(f"{product}_reason")
                or readiness.get(f"{product}_target") != target
            ):
                return None
        else:
            preview = self.preview(
                **scope, domains=("notes.note",), require_database_notes=True
            )
            if (
                not preview.notes_enabled
                or not preview.can_run
                or preview.notes_target != target
                or preview.automatic_notes_target != target
            ):
                return None
        # A foreground action may have stopped sync during the owner preview.
        if (
            self.notes_scope_getter() != scope
            or _automatic_target(
                self.state_repository.get_sync_v2_profile_state(**scope), product
            )
            != target
        ):
            return None
        return scope, target, preview

    @producer_call
    async def poll_automatic_media(self) -> str | None:
        """Send and receive managed files under the same admission as a manual run."""
        if self._media_run_lock.locked():
            return None
        async with self._media_run_lock:
            from tldw_chatbook.Backup_Recovery.participants import (
                run_finite_local_worker,
            )

            selected = await asyncio.to_thread(
                run_finite_local_worker, self._approved_automatic_preview, "media"
            )
            if selected is None:
                return None
            scope, target, _ = selected
            progress = await self._exchange_media(scope, target, enabling=False)
            _, message = self._media_summary(progress)
            self._automatic_media_last = (target, message)
            return message

    @producer_call
    async def poll_automatic_chat(self) -> str | None:
        """Exchange saved personal history even when there is no outbound work."""
        if self._chat_run_lock.locked():
            return None
        async with self._chat_run_lock:
            from tldw_chatbook.Backup_Recovery.participants import (
                run_finite_local_worker,
            )

            selected = await asyncio.to_thread(
                run_finite_local_worker, self._approved_automatic_preview, "chat"
            )
            if selected is None:
                return None
            scope, target, _ = selected
            _, message, _ = await self._exchange_chat(scope, target, automatic=True)
            self._automatic_chat_last = (target, message)
            return message

    @producer_call
    async def poll_automatic_notes(self) -> ManualSyncRunResult | None:
        """Run at most one bounded native pass, including pulls with zero local edits."""
        if self._notes_run_lock.locked():
            return None
        async with self._notes_run_lock:
            from tldw_chatbook.Backup_Recovery.participants import (
                run_finite_local_worker,
            )

            selected = await asyncio.to_thread(
                run_finite_local_worker,
                self._approved_automatic_preview,
                "database_notes",
            )
            if selected is None:
                return None
            scope, target, preview = selected
            result = await self._run_database_notes(
                scope, preview, target, automatic=True
            )
            if result.preview.automatic_notes_target == target:
                message = result.user_message
                if result.status == "ready":
                    message = "More Notes remain. Sync will continue automatically."
                self._automatic_notes_last = (target, message)
            return result

    async def _run_database_notes(
        self,
        scope: dict,
        preview: ManualSyncPreview,
        expected_target: tuple | None,
        *,
        automatic: bool = False,
    ) -> ManualSyncRunResult:
        if (
            not preview.notes_reason
            and expected_target is not None
            and expected_target != preview.notes_target
        ):
            preview = self._notes_blocked("storage_changed", preview=preview)
        if not preview.can_run or not preview.notes_enabled:
            reason = preview.notes_reason or "notes_not_enabled"
            return ManualSyncRunResult(
                "blocked", _NOTES_REASON_COPY[reason], {"reason": reason}, preview
            )
        phase = None
        complete = False
        try:
            progress = await self.local_first_sync_service.server_service.run_manual_database_notes(
                self.notes_database_getter(),
                **scope,
                expected_target=preview.notes_target,
            )
            phase = progress.phase if progress.phase in _NOTES_PHASES else None
            reason = _notes_reason(progress.reason) if progress.reason else None
            complete = progress.complete and phase == "complete"
        except PermissionError:
            reason = "permission_denied"
        except Exception:
            reason = "source_unavailable"
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker

        after = await asyncio.to_thread(
            run_finite_local_worker,
            self.preview,
            **scope,
            require_database_notes=True,
            domains=("notes.note",) if automatic else None,
        )
        if after.notes_target != preview.notes_target:
            after = self._notes_blocked(after.notes_reason or "storage_changed")
            reason = reason or after.notes_reason
        summary = (
            {"pending_count": after.pending_total}
            if after.notes_target is not None
            else {}
        )
        if phase is not None:
            summary["phase"] = phase
        if reason or phase is None:
            reason = reason or "source_unavailable"
            summary["reason"] = reason
            status = "conflict" if reason in _NOTES_REVIEW_REASONS else "blocked"
            message = _NOTES_REASON_COPY[reason]
        elif complete:
            status, message = "success", "Database Notes sync completed."
        else:
            status = "ready"
            message = f"Database Notes paused while {_NOTES_PHASES[phase]}. Run again to continue."
        count = (
            f" {after.pending_total} local {'Note' if after.pending_total == 1 else 'Notes'} awaiting sync."
            if after.notes_target is not None
            else ""
        )
        return ManualSyncRunResult(status, message + count, summary, after)

    def _can_prepare_notes_organization(
        self, profile: Mapping[str, Any], enrollment: Mapping[str, Any]
    ) -> bool:
        if (
            self.notes_organization_sync_service is None
            or not profile.get("authenticated_principal_id")
            or not callable(
                getattr(
                    self.local_first_sync_service,
                    "pull_notes_organization_history",
                    None,
                )
            )
            or not callable(
                getattr(
                    getattr(self.local_first_sync_service, "server_service", None),
                    "bootstrap_notes_organization_profile",
                    None,
                )
            )
            or enrollment.get("encryption_policy") != SERVER_TRUSTED_SYNC_POLICY
        ):
            return False
        capabilities = profile.get("capabilities") or {}
        domains = {"notes.note", "chat.conversation", *NOTES_ORGANIZATION_DOMAINS}
        versions = capabilities.get("supported_adapter_versions") or {}
        return domains.issubset(capabilities.get("domains") or ()) and all(
            1 in versions.get(domain, ()) for domain in domains
        )

    @producer_call
    async def run_once(
        self,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None = None,
        workspace_scope: str | None = None,
        domains: Sequence[str] | None = None,
        display_name: str = "Chatbook",
        enrolled_note_ids: set[str] | None = None,
        enrolled_conversation_ids: set[str] | None = None,
        prepare_notes_organization_only: bool = False,
        require_approved_notes_organization: bool = False,
        require_database_notes: bool = False,
        expected_notes_target: tuple | None = None,
        expected_profile_target: tuple | None = None,
    ) -> ManualSyncRunResult:
        """Execute one manual Sync v2 cycle after preflight allows it.

        Args:
            server_profile_id: Stable identifier for the configured server profile.
            authenticated_principal_id: Optional authenticated user or account scope.
            workspace_scope: Optional workspace scope for workspace-specific datasets.
            domains: Optional filter for legacy profiles. Enrolled Database Notes uses notes.note.
            require_database_notes: Bind a Settings run to the native Database Notes owner.
            expected_notes_target: The opaque source and enrollment shown for confirmation.
            expected_profile_target: Enrollment shown for an ordinary sync or organization confirmation.
            prepare_notes_organization_only: Run bootstrap and adoption without general sync.
            require_approved_notes_organization: Restrict organization setup and domains
                to approved profiles that support the complete group.

        Returns:
            Manual sync outcome, summary, and a post-run preview reflecting current
            pending outbox state when execution succeeds.

        Raises:
            None. Sync transport and local apply exceptions are returned as failed
            ManualSyncRunResult values.
        """

        scope = dict(
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
        )
        notes_only = require_database_notes or expected_notes_target is not None
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker

        preview = await asyncio.to_thread(
            run_finite_local_worker,
            self.preview,
            **scope,
            domains=None if prepare_notes_organization_only else domains,
            require_database_notes=notes_only,
        )
        metadata = (preview.profile or {}).get("dry_run_metadata") or {}
        native_profile = self._uses_native_notes(metadata)
        if expected_profile_target is not None:
            try:
                current_scope = (
                    await asyncio.to_thread(self.notes_scope_getter)
                    if self.notes_scope_getter is not None
                    else scope
                )
            except Exception:
                current_scope = None
            if (
                preview.profile_target != expected_profile_target
                or current_scope != scope
                or (native_profile and not prepare_notes_organization_only)
            ):
                blocked = self._blocked(
                    "The selected sync profile or library changed. Preview sync again."
                )
                return ManualSyncRunResult(
                    "blocked",
                    blocked.user_message,
                    {"reason": "sync_selection_changed"},
                    blocked,
                )
        if notes_only or (native_profile and not prepare_notes_organization_only):
            if prepare_notes_organization_only:
                preview = self._notes_blocked("domain_ineligible", preview=preview)
            async with self._notes_run_lock:
                return await self._run_database_notes(
                    scope, preview, expected_notes_target
                )
        if preview.notes_reason and not preview.can_prepare_notes_organization:
            return ManualSyncRunResult("blocked", preview.user_message, {}, preview)
        selected_domains = self._domains(domains)
        organization_service = self.notes_organization_sync_service
        if organization_service is not None and require_approved_notes_organization:
            profile = (
                self.state_repository.get_sync_v2_profile_state(
                    server_profile_id=server_profile_id,
                    authenticated_principal_id=authenticated_principal_id,
                    workspace_scope=workspace_scope,
                )
                or {}
            )
            if not self._can_prepare_notes_organization(
                profile, profile.get("dry_run_metadata") or {}
            ):
                organization_service = None
                selected_domains = tuple(
                    domain
                    for domain in selected_domains
                    if domain not in NOTES_ORGANIZATION_DOMAINS
                )
        if organization_service is not None:
            profile = preview.profile or {}
            metadata = profile.get("dry_run_metadata") or {}
            if (
                (
                    preview.status == "preview-only"
                    and not preview.can_prepare_notes_organization
                )
                or (native_profile and not preview.can_prepare_notes_organization)
                or (
                    prepare_notes_organization_only
                    and not self._can_prepare_notes_organization(profile, metadata)
                )
                or (
                    metadata.get("enrollment_only") is True
                    and not prepare_notes_organization_only
                )
            ):
                return ManualSyncRunResult(
                    status="blocked",
                    user_message=preview.user_message,
                    summary={},
                    preview=preview,
                )
            durable_note_ids, durable_conversation_ids = self._durable_dependency_ids()
            organization = organization_service.for_server_profile(server_profile_id)
            enrollment = await organization.advance_enrollment(
                server_service=self.local_first_sync_service.server_service,
                local_first_service=self.local_first_sync_service,
                server_profile_id=server_profile_id,
                authenticated_principal_id=authenticated_principal_id,
                workspace_scope=workspace_scope,
                display_name=display_name,
                enrolled_note_ids=set(
                    durable_note_ids if enrolled_note_ids is None else enrolled_note_ids
                ),
                enrolled_conversation_ids=set(
                    durable_conversation_ids
                    if enrolled_conversation_ids is None
                    else enrolled_conversation_ids
                ),
            )
            if enrollment.get("status") != "ready":
                preview = await asyncio.to_thread(
                    run_finite_local_worker, self.preview, **scope
                )
                reviews = self._conflict_review_items(
                    profile=preview.profile,
                    domains=selected_domains,
                )
                message = "Manual Sync is waiting for Notes organization enrollment."
                if not preview.notes_enabled:
                    preview = replace(
                        preview, status="blocked", can_run=False, user_message=message
                    )
                return ManualSyncRunResult(
                    status="conflict" if reviews else "blocked",
                    user_message=message,
                    summary={"notes_organization_enrollment": dict(enrollment)},
                    preview=preview,
                    conflict_reviews=reviews,
                )
            if prepare_notes_organization_only:
                return ManualSyncRunResult(
                    status="success",
                    user_message="Notes organization setup is ready.",
                    summary={"notes_organization_enrollment": dict(enrollment)},
                    preview=self.preview(
                        server_profile_id=server_profile_id,
                        authenticated_principal_id=authenticated_principal_id,
                        workspace_scope=workspace_scope,
                    ),
                )
            preview = self.preview(**scope, domains=selected_domains)
        if preview.notes_enabled:
            preview = self._notes_blocked("storage_changed", preview=preview)
        if not preview.can_run or prepare_notes_organization_only:
            return ManualSyncRunResult(
                status="blocked",
                user_message=preview.user_message,
                summary={},
                preview=preview,
            )
        try:
            summary = await self.local_first_sync_service.sync_once(
                server_profile_id=server_profile_id,
                authenticated_principal_id=authenticated_principal_id,
                workspace_scope=workspace_scope,
                domains=list(selected_domains),
            )
        except Exception as exc:
            return ManualSyncRunResult(
                status="failed",
                user_message=f"Manual Sync failed: {exc}",
                summary={"error": str(exc), "error_type": type(exc).__name__},
                preview=preview,
                conflict_reviews=self._conflict_review_items(
                    profile=preview.profile,
                    domains=selected_domains,
                ),
            )
        status, message = self._result_copy(summary)
        post_preview = self.preview(
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
            domains=selected_domains,
        )
        return ManualSyncRunResult(
            status=status,
            user_message=message,
            summary=dict(summary),
            preview=post_preview,
            conflict_reviews=self._conflict_review_items(
                profile=post_preview.profile or preview.profile,
                domains=selected_domains,
            ),
        )

    def list_conflict_reviews(
        self,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None = None,
        workspace_scope: str | None = None,
        domains: Sequence[str] | None = None,
    ) -> tuple[SyncV2ConflictReviewItem, ...]:
        """Expose generic and Notes-owned reviews for the active profile."""

        profile = self.state_repository.get_sync_v2_profile_state(
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
        )
        return self._conflict_review_items(
            profile=profile,
            domains=self._domains(domains),
        )

    def resolve_notes_organization_adoption(
        self,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None = None,
        workspace_scope: str | None = None,
        review_id: str,
        action: str,
        new_name: str | None = None,
    ) -> bool:
        """Resolve one Notes-owned review through the active-profile seam."""

        profile = self.state_repository.get_sync_v2_profile_state(
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
        )
        if profile is None or not profile.get("dataset_id"):
            raise ValueError("persisted Notes organization profile is required")
        repository = self._notes_repository_for_profile(server_profile_id)
        if repository is None:
            raise ValueError("Notes organization repository is required")
        from ..DB.base_db import operation_owned_connection

        with (
            operation_owned_connection(repository.db),
            repository.db.transaction(immediate=True) as cursor,
        ):
            if not cursor.execute(
                """SELECT 1 FROM notes_organization_adoption_reviews
                   WHERE review_id=? AND server_profile_id=? AND dataset_id=? AND state='open'""",
                (review_id, server_profile_id, profile["dataset_id"]),
            ).fetchone():
                return False
            return SyncV2ConflictReviewService(
                state_repository=self.state_repository,
                notes_repository=repository,
                notes_organization_sync_service=self.notes_organization_sync_service,
            ).resolve_notes_organization_adoption(
                review_id=review_id,
                action=action,
                new_name=new_name,
            )

    def _blocked(
        self,
        message: str,
        profile: Mapping[str, Any] | None = None,
    ) -> ManualSyncPreview:
        return ManualSyncPreview(
            status="blocked",
            can_run=False,
            pending_total=0,
            pending_by_domain={},
            user_message=message,
            profile=profile,
        )

    def _domains(self, domains: Sequence[str] | None) -> tuple[str, ...]:
        selected = tuple(
            str(domain).strip() for domain in (domains or self.default_domains)
        )
        filtered = tuple(domain for domain in selected if domain)
        if self.notes_organization_sync_service is None:
            return filtered
        return tuple(dict.fromkeys((*filtered, *NOTES_ORGANIZATION_DOMAINS)))

    def _durable_dependency_ids(self) -> tuple[set[str], set[str]]:
        """Return current note/conversation identities from durable sync heads."""

        repository = self.notes_repository
        if repository is None:
            return set(), set()
        rows = (
            repository.db.get_connection()
            .execute(
                "SELECT head.entity, head.entity_id FROM sync_log AS head "
                "JOIN ("
                "SELECT entity, entity_id, MAX(change_id) AS change_id "
                "FROM sync_log WHERE entity IN ('notes', 'conversations') "
                "GROUP BY entity, entity_id"
                ") AS latest ON latest.change_id = head.change_id "
                "WHERE head.operation <> 'delete' "
                "ORDER BY head.entity, head.entity_id"
            )
            .fetchall()
        )
        note_ids = {
            str(row[1]) for row in rows if str(row[0]) == "notes" and str(row[1])
        }
        conversation_ids = {
            str(row[1])
            for row in rows
            if str(row[0]) == "conversations" and str(row[1])
        }
        return note_ids, conversation_ids

    def _conflict_review_items(
        self,
        *,
        profile: Mapping[str, Any] | None,
        domains: Sequence[str],
    ) -> tuple[SyncV2ConflictReviewItem, ...]:
        if profile is None:
            return ()
        dataset_id = str(profile.get("dataset_id") or "").strip()
        if not dataset_id:
            return ()
        repository = self._notes_repository_for_profile(
            str(profile["server_profile_id"])
        )
        service = SyncV2ConflictReviewService(
            state_repository=self.state_repository,
            notes_repository=repository,
            notes_organization_sync_service=self.notes_organization_sync_service,
        )
        generic = service.build_review_items(
            server_profile_id=str(profile["server_profile_id"]),
            authenticated_principal_id=profile.get("authenticated_principal_id"),
            workspace_scope=profile.get("workspace_scope"),
            dataset_id=dataset_id,
            domains=domains,
        )
        return generic + service.build_notes_organization_adoption_items(
            dataset_id=dataset_id
        )

    def _notes_repository_for_profile(self, server_profile_id: str) -> Any | None:
        repository = self.notes_repository
        if repository is None:
            return None
        if repository.server_profile_id == server_profile_id:
            return repository
        return type(repository)(
            repository.db,
            server_profile_id=server_profile_id,
        )

    @staticmethod
    def _result_copy(summary: Mapping[str, Any]) -> tuple[ManualSyncStatus, str]:
        conflicts = list(summary.get("push_conflicts") or []) + list(
            summary.get("conflicts") or []
        )
        if conflicts:
            return (
                "conflict",
                f"Manual Sync found {len(conflicts)} conflict(s); review is required before completion.",
            )
        retained = int(summary.get("outbox_retained") or 0)
        rejected = list(summary.get("rejected_envelopes") or [])
        if retained or rejected:
            return (
                "partial-failure",
                (
                    "Manual Sync partially completed: "
                    f"{summary.get('outbox_dispatched', 0)} outgoing dispatched, "
                    f"{retained} retained for retry."
                ),
            )
        return (
            "success",
            (
                "Manual Sync completed: "
                f"{summary.get('outbox_dispatched', 0)} outgoing dispatched, "
                f"{summary.get('pulled_envelopes', 0)} pulled, "
                f"{summary.get('applied_envelopes', 0)} applied."
            ),
        )
