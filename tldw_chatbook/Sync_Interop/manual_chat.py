"""Explicit Settings enrollment and bounded exchange of native Chat conversations and messages."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from functools import partial
from io import BytesIO
import json
import sqlite3
from typing import TYPE_CHECKING, Any

from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_chatbook.DB.base_db import operation_owned_connection
from tldw_chatbook.runtime_policy.types import PolicyDeniedError
from tldw_chatbook.tldw_api.exceptions import TLDWAPIError
from tldw_chatbook.tldw_api.sync_schemas import SyncV2ProfileBootstrapRequest

from .chat_attachments import FEATURE as ATTACHMENTS_FEATURE
from .manual_product_source import (
    NativeProductSource,
    _Blocked,
    _default_dataset,
    _device_matches,
    _source,
    reservation_feature,
)
from .native_device_sequence import reserve_device_sequence
from .notes_first_link import api_block_reason
from .sync_state import SERVER_TRUSTED_SYNC_POLICY

if TYPE_CHECKING:
    from .server_sync_service import ServerSyncService

DOMAINS = ("chat.conversation", "chat.message")
FEATURE = "chat_first_link_capture_v1"
_ERRORS = (
    RecoveryRequired,
    OSError,
    ValueError,
    sqlite3.Error,
    CharactersRAGDBError,
    PolicyDeniedError,
    TLDWAPIError,
)
_COPY = {
    "server_upgrade_required": "The home needs a compatible version of Chat sync.",
    "scope_ineligible": "Select the enrolled account and its Default workspace.",
    "enrollment_required": "Enroll the account in Manual Sync before enabling Chat.",
    "storage_changed": "The local Chat library or its enrollment was replaced. Recover the enrolled library before syncing.",
    "source_unavailable": "The selected Chat library or account is unavailable.",
    "device_revoked": "This device is no longer enrolled with the home.",
    "permission_denied": "The current account or runtime policy denied Chat sync.",
    "server_unavailable": "The home could not be reached. Retry Sync Chat now.",
    "chat_undo_open": "A message deletion is waiting for Undo or Done in the Console.",
    "chat_attachment_dependency": "A message is waiting for Chat attachment sync to be enabled.",
    "chat_attachment_upgrade_required": "This home contains attachments. Include Chat attachments to receive the complete conversation.",
    "chat_attachment_manifest_invalid": "A message has file metadata that cannot be exchanged safely.",
    "chat_attachment_limit": "A message exceeds the attachment size or count supported by the home.",
    "chat_attachment_bytes_unverified": "The file bytes could not be verified. Retry Sync Chat now.",
    "chat_canvas_dependency": "A chat is waiting for its Canvas document to be supported by sync.",
    "chat_assistant_dependency": "A conversation is waiting for its named assistant to be supported by sync.",
    "chat_workspace_dependency": "A conversation is waiting for its workspace to be supported by sync.",
    "chat_continuation_unsupported": "The home cannot exchange this message’s continuation data.",
    "chat_message_sidecar_unsupported": "The home cannot exchange all the authored data on a message.",
    "chat_variant_unsupported": "A message has saved variants that the home cannot exchange yet.",
    "chat_conversation_branch_unsupported": "A conversation fork needs its source relationship before it can sync.",
    "chat_unsettled_message": "A reply is still being generated. Sync again after it finishes.",
    "chat_parent_message_unavailable": "A message is waiting for its parent message to sync.",
    "chat_parent_conversation_unavailable": "A message is waiting for its conversation to sync.",
    "chat_identity_collision": "Both libraries have an independent chat with the same ID. Both copies were kept for review.",
    "chat_local_change": "This device and the home changed the same chat. Both copies were kept for review.",
    "chat_immutable_message_changed": "This message was edited in place. The home supports a new message variant for that change.",
    "chat_unverified_writer": "A local chat changed outside its enrolled account. The change was kept on this device.",
    "home_chat_review": "Some home conversations or messages need review before they can sync.",
    "chat_history_unavailable": "The home could not confirm materialized Chat history. Retry after recovery.",
    "chat_home_rollback": "The home is missing a Chat change it previously accepted. Recover the home’s sync history before retrying.",
}

# Only product-level holds may be scanned past. Invalid routing, receipts and
# hashes stop the whole exchange before further home or product mutations.
_REVIEW_HOLDS = {
    "chat_identity_collision",
    "chat_local_change",
    "chat_unpublished_descendant",
    "chat_parent_conversation_unavailable",
    "chat_parent_message_unavailable",
    "chat_parent_needs_review",
    "chat_conversation_fields_unsupported",
    "chat_conversation_branch_unsupported",
    "chat_assistant_dependency",
    "chat_workspace_dependency",
    "chat_message_fields_unsupported",
    "chat_attachment_dependency",
    "chat_attachment_bytes_unverified",
    "chat_attachment_limit",
    "chat_canvas_dependency",
    "chat_immutable_message_changed",
    "chat_head_mismatch",
    "chat_creation_time_changed",
    "chat_prior_review",
}


def reason_message(reason: str) -> str:
    return _COPY.get(reason, "A Chat change needs review before it can sync.")


def _reason(error: Exception) -> str:
    if isinstance(error, _Blocked):
        return error.args[0]
    if isinstance(error, TLDWAPIError):
        detail = (getattr(error, "response_data", None) or {}).get("detail")
        if (
            isinstance(detail, dict)
            and detail.get("error_code") == "chat_attachment_upgrade_required"
        ):
            return "chat_attachment_upgrade_required"
        return api_block_reason(error)
    if isinstance(error, PolicyDeniedError):
        return "permission_denied"
    return "source_unavailable"


class _ChatSource(NativeProductSource):
    selection_key = "manual_chat"
    domains = DOMAINS

    def validate_profile(self) -> None:
        if self.selection:
            if self.selection.get("domains") != list(DOMAINS) or not self.selection.get(
                "server_owner_user_id"
            ):
                raise _Blocked("source_unavailable")
        elif (
            self.profile["capabilities"].get("compatibility_flags", {}).get(FEATURE)
            is not True
        ):
            raise _Blocked("server_upgrade_required")

    def check_binding(self, dataset: str | None = None) -> None:
        with self.db.transaction() as cursor:
            row = cursor.execute("""SELECT server_profile_id,authenticated_principal_id,dataset_id,
                device_id,source_dev,source_ino FROM chat_sync_binding WHERE singleton=1""").fetchone()
        if row:
            if tuple(row[4:]) != self.product_id:
                raise _Blocked("storage_changed")
            if (
                (row[0], row[1], row[3]) != (self.server, self.principal, self.device)
                or dataset is not None
                and row[2] != dataset
            ):
                raise _Blocked("scope_ineligible")

    async def negotiate(
        self, *, enabling: bool = False, include_attachments: bool = False
    ) -> dict:
        self.require_server()
        with self.provider.sync_client_for_principal(
            self.server, self.principal
        ) as client:
            profile = await client.get_sync_v2_profile(device_id=self.device)
            self.check()
            _device_matches(profile, self.device)
            if (
                enabling
                and self.selection is None
                and (
                    not profile.profile_bootstrapped and profile.dataset is None
                    or reservation_feature(profile.capabilities.compatibility_flags) is not None
                )
            ):
                self.service._enforce("sync.v2.dry_run.server")
                instance = (
                    {"manual_product_dataset_id": profile.active_dataset_id}
                    if profile.active_dataset_id and profile.capabilities.compatibility_flags.get("manual_profile_reservation_v1") is True
                    else {}
                )
                profile = await client.bootstrap_sync_v2_profile(
                    SyncV2ProfileBootstrapRequest(device_id=self.device, requested_domains=list(DOMAINS), client_instance=instance)
                )
                self.check()
            dataset = _default_dataset(profile, self.device, DOMAINS).dataset_id
            self.check_binding(dataset)
            cap = await client.get_sync_v2_capabilities(dataset_id=dataset)
            self.check()
        if (
            cap.compatibility_flags.get(FEATURE) is not True
            or not set(DOMAINS).issubset(cap.domains)
            or any(
                1 not in cap.supported_adapter_versions.get(d, ())
                or 1 not in cap.writable_adapter_versions.get(d, ())
                for d in DOMAINS
            )
            or not {"upsert", "tombstone"}.issubset(cap.operations.get(DOMAINS[0], ()))
            or not {"append", "tombstone"}.issubset(cap.operations.get(DOMAINS[1], ()))
            or cap.encryption.get("ready") is not True
            or cap.encryption.get("policy") != SERVER_TRUSTED_SYNC_POLICY
            or SERVER_TRUSTED_SYNC_POLICY not in cap.encryption_policies
        ):
            raise _Blocked("server_upgrade_required")
        binary = include_attachments or bool((self.selection or {}).get("attachments"))
        if binary:
            transport = cap.blob_transfer
            chunk = cap.quota.get("max_chunk_bytes")
            max_blob = cap.quota.get("max_blob_bytes")
            if (
                cap.compatibility_flags.get(ATTACHMENTS_FEATURE) is not True
                or 2 not in cap.supported_adapter_versions.get(DOMAINS[1], ())
                or 2 not in cap.writable_adapter_versions.get(DOMAINS[1], ())
                or any(
                    transport.get(f) is not True
                    for f in (
                        "supported",
                        "resumable_upload",
                        "resumable_download",
                        "chunk_checksums",
                    )
                )
                or transport.get("full_checksum") != "sha256"
                or type(chunk) is not int
                or chunk <= 0
                or type(max_blob) is not int
                or max_blob <= 0
            ):
                raise _Blocked("server_upgrade_required")
            self.chunk_size = min(1024 * 1024, chunk)
            self.max_blob_bytes = max_blob
        selected = dict(
            domains=list(DOMAINS),
            adapter_version=1,
            dataset_id=dataset,
            device_id=self.device,
            server_owner_user_id=profile.user_id,
            source_identity=list(self.product_id),
            state_identity=list(self.state_id),
            storage_generation=self.storage_generation,
            enrolled_dataset_id=self.profile["dataset_id"],
            enrollment_revision=self.profile["updated_at"],
            credential_binding=self.credential_binding,
        )
        if binary:
            selected["attachments"] = True
        previous = dict(self.selection or {})
        if include_attachments:
            previous["attachments"] = True
        if self.selection is not None and previous != selected:
            raise _Blocked("scope_ineligible")
        return selected

    def authorize_selection(self, dataset: str) -> None:
        self.check_runtime()
        self.check_binding(dataset)
        self.require_server()
        with self.provider.sync_client_for_principal(self.server, self.principal):
            pass

    def attach(self):
        from .chat_replica import ChatReplicaOwner

        self.check()
        if not self.selection:
            raise _Blocked("enrollment_required")
        owner = ChatReplicaOwner(
            self.db,
            server_profile_id=self.server,
            authenticated_principal_id=self.principal,
            dataset_id=self.selection["dataset_id"],
            device_id=self.device,
            server_owner_user_id=self.selection["server_owner_user_id"],
            check_scope=self.check_capture,
            include_attachments=self.selection.get("attachments") is True,
        )
        owner.bind()
        return owner

    def check_capture(self) -> None:
        """Keep local edits when their enrolled account or storage cannot be verified."""
        try:
            self.check()
        except _ERRORS:
            raise _Blocked("source_unavailable") from None

    @contextmanager
    def request(self):
        self.check()
        self.require_server()
        with self.provider.sync_client_for_principal(
            self.server, self.principal
        ) as client:
            yield client
        self.check()
        self.require_server()


def preview(
    service: ServerSyncService, db: CharactersRAGDB, scope: dict
) -> dict[str, Any]:
    """Inspect the device's native Chat selection without contacting its home."""
    if service is None or db is None:
        return {}
    try:
        with (
            _source(service, db, scope, source_type=_ChatSource) as source,
            operation_owned_connection(db, read_only=True),
        ):
            source.require_server()
            source.check_binding(
                source.selection["dataset_id"] if source.selection else None
            )
            hold = None
            if source.selection:
                with db.transaction() as cursor:
                    hold = cursor.execute(
                        "SELECT reason FROM chat_sync_review_holds ORDER BY server_cursor LIMIT 1"
                    ).fetchone()
            source.check()
            return dict(
                chat_enabled=bool(source.selection),
                can_enable_chat=not source.selection,
                chat_attachments_enabled=bool(
                    (source.selection or {}).get("attachments")
                ),
                can_enable_chat_attachments=not bool(
                    (source.selection or {}).get("attachments")
                )
                and source.profile["capabilities"]
                .get("compatibility_flags", {})
                .get(ATTACHMENTS_FEATURE)
                is True,
                chat_target=source.target,
                chat_hold=hold[0] if hold else None,
            )
    except _ERRORS as exc:
        return dict(chat_reason=_reason(exc))


def reattach(service: ServerSyncService, db: CharactersRAGDB, scope: dict) -> bool:
    """Restore the enrolled editor's authority during local or connected startup."""
    from .chat_replica import ChatSyncHold

    try:
        with (
            _source(service, db, scope, source_type=_ChatSource) as source,
            operation_owned_connection(db),
        ):
            source.attach()
            return True
    except (*_ERRORS, ChatSyncHold):
        return False


async def enable(
    service: ServerSyncService,
    db: CharactersRAGDB,
    scope: dict,
    expected_target: tuple,
    *,
    include_attachments: bool = False,
) -> str | None:
    """Select the reviewed home for Chat, independently of Notes."""
    from .chat_replica import ChatSyncHold

    try:
        if expected_target is None:
            raise _Blocked("source_unavailable")
        with _source(
            service, db, scope, expected_target, source_type=_ChatSource
        ) as source:
            selected = await source.negotiate(
                enabling=True, include_attachments=include_attachments
            )
            if selected != source.selection:
                source.check()
                if not source.state.select_manual_product(
                    **scope,
                    product=source.selection_key,
                    device_id=source.device,
                    dataset_id=source.profile["dataset_id"],
                    enrollment_revision=source.profile["updated_at"],
                    selection=selected,
                    previous_selection=source.selection,
                    authorize=partial(
                        source.authorize_selection, selected["dataset_id"]
                    ),
                ):
                    raise _Blocked("source_unavailable")
                source.selection = selected
            source.attach()
        return None
    except ChatSyncHold as error:
        return error.code
    except _ERRORS as error:
        return _reason(error)


def _checkpoint(source, kind, value=None):
    args = dict(
        **source.scope,
        source_authority="server",
        domain="chat",
        remote_collection=f"native-chat-v1/{source.target[0].hex()}/{kind}",
    )
    source.check()
    if value is not None:
        source.state.set_remote_pull_cursor(**args, cursor=json.dumps(value))
    else:
        saved = source.state.get_remote_pull_cursor(**args).cursor
        return json.loads(saved) if saved is not None else None


async def _capture_home(source, limit, budget):
    checkpoint = _checkpoint(source, "capture") or {}
    if checkpoint.get("complete"):
        return True, None
    for _ in range(budget):
        phase = checkpoint.get("phase", "conversations")
        with source.request() as client:
            page = await client.capture_sync_v2_chat_first_link(
                dataset_id=source.selection["dataset_id"],
                device_id=source.device,
                phase=phase,
                after_id=checkpoint.get("after"),
                limit=limit,
            )
        held = checkpoint.get("held", 0) + page.counts.held
        waiting = checkpoint.get("waiting", 0) + page.counts.waiting
        captured = checkpoint.get("captured", 0) + page.counts.captured
        if page.scan_complete:
            if waiting and captured:
                checkpoint = dict(phase="messages", held=held)
            elif held or waiting:
                _checkpoint(source, "capture", {})
                return False, "home_chat_review"
            else:
                _checkpoint(source, "capture", {"complete": True})
                return True, None
        else:
            checkpoint = dict(
                phase=page.next_phase,
                after=page.next_after_id,
                held=held,
                waiting=waiting,
                captured=captured,
            )
        _checkpoint(source, "capture", checkpoint)
    return False, None


def _validate_page(page, source, start: int, limit: int) -> int:
    end = page.next_cursor
    if (
        page.dataset_id != source.selection["dataset_id"]
        or page.from_cursor not in (None, start)
        or not isinstance(end, str)
        or not 1 <= len(end) <= 19
        or not end.isascii()
        or not end.isdecimal()
        or not start <= int(end) <= 2**63 - 1
        or page.has_more
        and int(end) == start
        or len(page.envelopes) > limit
    ):
        raise _Blocked("chat_history_unavailable")
    previous = start
    for event in page.envelopes:
        if (
            event.dataset_id != page.dataset_id
            or event.domain not in DOMAINS
            or event.adapter_version != 1
            or type(event.server_cursor) is not int
            or not previous < event.server_cursor <= int(end)
            or event.server_sequence not in (None, event.server_cursor)
            or event.device_id == source.device
            or event.status != "accepted"
        ):
            raise _Blocked("chat_history_unavailable")
        previous = event.server_cursor
    return int(end)


def _local(source, method, *args):
    from .sync_state_repository import automatic_profile_worker

    with automatic_profile_worker(), operation_owned_connection(source.db):
        source.check()
        return method(*args)


async def _frontier(source, owner):
    from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker

    witness = await asyncio.to_thread(
        run_finite_local_worker, _local, source, owner.last_published
    )
    with source.request() as client:
        target = await client.get_sync_v2_chat_frontier(
            dataset_id=source.selection["dataset_id"],
            device_id=source.device,
            witness_cursor=witness[0] if witness else None,
        )
    if witness and target.witness_envelope_id != witness[1]:
        raise _Blocked("chat_home_rollback")
    return target


def _check_transfer(source):
    source.check()
    source.require_server()


async def _upload_files(source, owner, request):
    from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
    from .chat_capture import ChatSyncHold
    from .product_blobs import upload_blob

    event = request.envelopes[0]
    files = event.payload["attachments"]
    contents = await asyncio.to_thread(
        run_finite_local_worker, _local, source, owner.outgoing_attachments, request
    )
    for item, data in zip(files, contents, strict=True):
        with source.request() as client, BytesIO(data) as stream:
            try:
                await upload_blob(
                    client,
                    dataset_id=event.dataset_id,
                    device_id=source.device,
                    domain=event.domain,
                    object_id=event.object_id,
                    attachment_id=item["attachment_id"],
                    content_type=item["mime_type"],
                    size_bytes=item["size_bytes"],
                    payload_hash="sha256:" + item["sha256"],
                    source=stream,
                    check=partial(_check_transfer, source),
                    chunk_size=source.chunk_size,
                )
            except ValueError:
                raise ChatSyncHold("chat_attachment_bytes_unverified") from None


async def _apply_files(source, owner, event):
    from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
    from .chat_capture import ChatSyncHold

    try:
        # This also checks lineage, scope, collisions and existing receipts before
        # requesting potentially large bytes. A replay needs no network access.
        return await asyncio.to_thread(
            run_finite_local_worker, _local, source, owner.apply, event
        )
    except ChatSyncHold as exc:
        if exc.code != "chat_attachment_bytes_unverified":
            raise
    from .product_blobs import download_blob

    files = event.payload["attachments"]
    if any(item["size_bytes"] > source.max_blob_bytes for item in files):
        raise ChatSyncHold("chat_attachment_limit")
    contents = []
    for item in files:
        with source.request() as client, BytesIO() as destination:
            try:
                await download_blob(
                    client,
                    dataset_id=event.dataset_id,
                    attachment_id=item["attachment_id"],
                    content_type=item["mime_type"],
                    size_bytes=item["size_bytes"],
                    payload_hash="sha256:" + item["sha256"],
                    destination=destination,
                    check=partial(_check_transfer, source),
                    chunk_size=source.chunk_size,
                )
            except ValueError:
                raise ChatSyncHold("chat_attachment_bytes_unverified") from None
            except TLDWAPIError as error:
                if getattr(error, "status_code", None) == 404:
                    raise ChatSyncHold("chat_attachment_bytes_unverified") from None
                raise
            contents.append(destination.getvalue())
    return await asyncio.to_thread(
        run_finite_local_worker, _local, source, owner.apply, event, tuple(contents)
    )


async def _receive_versioned(source, owner, progress, limit, budget, target):
    """Checkpoint home-signed pages only after every attachment is durable."""
    from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
    from .chat_capture import ChatSyncHold

    if not target.initial_pull_cursor:
        raise _Blocked("server_upgrade_required")
    start = [0, target.initial_pull_cursor]
    applied = _checkpoint(source, "applied-files") or start
    hold = await asyncio.to_thread(
        run_finite_local_worker, _local, source, owner.first_hold
    )
    bookmark = (_checkpoint(source, "scan-files") or applied) if hold else applied
    frontier = target.through_server_cursor
    if bookmark[0] > frontier:
        raise _Blocked("chat_history_unavailable")
    if hold and bookmark[0] == frontier:
        bookmark = applied
    if bookmark[0] == frontier:
        return True
    for _ in range(budget):
        try:
            with source.request() as client:
                page = await client.pull_sync_v2_envelopes(
                    dataset_id=source.selection["dataset_id"],
                    device_id=source.device,
                    domains=list(DOMAINS),
                    cursor=bookmark[1],
                    page_size=limit,
                    include_own_changes=False,
                )
        except TLDWAPIError as error:
            detail = (getattr(error, "response_data", None) or {}).get("detail")
            if (
                bookmark != start
                and isinstance(detail, dict)
                and detail.get("error_code") == "sync_pull_token_invalid"
            ):
                # The old signed token may have expired or another selected
                # domain changed its negotiation. Replay from authenticated zero.
                bookmark = applied = start
                _checkpoint(source, "applied-files", start)
                _checkpoint(source, "scan-files", start)
                continue
            raise
        if (
            page.dataset_id != source.selection["dataset_id"]
            or not page.envelopes
            or len(page.envelopes) > limit
            or not isinstance(page.next_cursor, str)
            or not 1 <= len(page.next_cursor) <= 16384
            or page.next_cursor == bookmark[1]
        ):
            raise _Blocked("chat_history_unavailable")
        last = bookmark[0]
        for event in page.envelopes:
            if (
                event.dataset_id != page.dataset_id
                or event.domain not in DOMAINS
                or type(event.server_cursor) is not int
                or event.server_cursor <= last
                or event.server_sequence not in (None, event.server_cursor)
                or event.device_id == source.device
                or event.status != "accepted"
                or event.apply_status != "applied"
            ):
                raise _Blocked("chat_history_unavailable")
            if event.server_cursor > frontier:
                # New home changes raced this observation. Repeat this page under
                # its new frontier; committed receipts make the prefix idempotent.
                return False
            last = event.server_cursor
            try:
                if await _apply_files(source, owner, event):
                    progress["received"] += 1
            except ChatSyncHold as error:
                if error.code not in _REVIEW_HOLDS:
                    raise
                await asyncio.to_thread(
                    run_finite_local_worker,
                    _local,
                    source,
                    owner.hold_incoming,
                    event,
                    error.code,
                )
        hold = await asyncio.to_thread(
            run_finite_local_worker, _local, source, owner.first_hold
        )
        bookmark = [last, page.next_cursor]
        # A held event may share the page with unrelated successful records.
        # Keep its entire page replayable before committing the scan token.
        if not hold or last < hold[0]:
            applied = bookmark
            _checkpoint(source, "applied-files", applied)
        _checkpoint(source, "scan-files", bookmark)
        if last == frontier:
            if hold:
                progress["reason"] = hold[1]
            return True
        if not page.has_more:
            raise _Blocked("chat_history_unavailable")
    return False


async def _receive(source, owner, progress, limit, budget):
    from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
    from .chat_replica import ChatSyncHold

    target = await _frontier(source, owner)
    if source.selection.get("attachments"):
        return await _receive_versioned(source, owner, progress, limit, budget, target)
    frontier = target.through_server_cursor
    applied = _checkpoint(source, "pull") or 0
    hold = await asyncio.to_thread(
        run_finite_local_worker, _local, source, owner.first_hold
    )
    cursor = max(applied, _checkpoint(source, "scan") or 0) if hold else applied
    # When the scan reaches the end, retry the oldest held object on the next pass.
    if hold and cursor == frontier:
        cursor = applied
    if cursor == frontier:
        return True
    if cursor > frontier:
        raise _Blocked("chat_history_unavailable")
    for _ in range(budget):
        with source.request() as client:
            page = await client.pull_sync_v2_envelopes(
                dataset_id=source.selection["dataset_id"],
                device_id=source.device,
                domains=list(DOMAINS),
                cursor=str(cursor),
                page_size=limit,
                include_own_changes=False,
            )
        end = _validate_page(page, source, cursor, limit)
        for event in page.envelopes:
            if event.apply_status != "applied" or event.server_cursor > frontier:
                raise _Blocked("chat_history_unavailable")
            try:
                newly_applied = await asyncio.to_thread(
                    run_finite_local_worker, _local, source, owner.apply, event
                )
            except ChatSyncHold as error:
                if error.code not in _REVIEW_HOLDS:
                    raise
                await asyncio.to_thread(
                    run_finite_local_worker,
                    _local,
                    source,
                    owner.hold_incoming,
                    event,
                    error.code,
                )
                if hold is None:
                    hold = (event.server_cursor, error.code)
            else:
                if newly_applied:
                    progress["received"] += 1
                if hold and hold[0] == event.server_cursor:
                    hold = await asyncio.to_thread(
                        run_finite_local_worker, _local, source, owner.first_hold
                    )
            if hold is None or event.server_cursor < hold[0]:
                applied = event.server_cursor
                _checkpoint(source, "pull", applied)
            if hold:
                _checkpoint(source, "scan", event.server_cursor)
            if event.server_cursor == frontier:
                if hold:
                    progress["reason"] = hold[1]
                return True
        if end >= frontier or not page.has_more:
            raise _Blocked("chat_history_unavailable")
        if end != cursor:
            _checkpoint(source, "scan" if hold else "pull", end)
        cursor = end
    if hold:
        progress["reason"] = hold[1]
    return False


async def run(
    service: ServerSyncService,
    db: CharactersRAGDB,
    scope: dict,
    expected_target: tuple,
    *,
    page_size: int = 50,
    max_pages: int = 20,
) -> dict[str, Any]:
    """Capture both populated stores, then exchange ordered, resumable Chat changes."""
    from .chat_replica import ChatSyncHold

    progress = dict(complete=False, sent=0, received=0, reason=None)
    try:
        if expected_target is None:
            raise _Blocked("source_unavailable")
        with _source(
            service, db, scope, expected_target, source_type=_ChatSource
        ) as source:
            if source.selection is None:
                raise _Blocked("enrollment_required")
            await source.negotiate()
            if source.selection.get("attachments"):
                with source.request() as client:
                    await client.enable_sync_v2_chat_attachment_version(
                        device_id=source.device,
                        server_owner_user_id=source.selection["server_owner_user_id"],
                        dataset_id=(
                            source.selection["dataset_id"]
                            if source.profile["capabilities"].get("compatibility_flags", {}).get("manual_profile_reservation_v1") is True
                            else None
                        ),
                    )
            from tldw_chatbook.Backup_Recovery.participants import (
                run_finite_local_worker,
            )

            owner = await asyncio.to_thread(
                run_finite_local_worker, _local, source, source.attach
            )
            if not (_checkpoint(source, "capture") or {}).get("complete"):
                # Capture can write pre-enrollment rows on the home. Verify any
                # prior acknowledgement before asking a restored home to do so.
                await _frontier(source, owner)
            captured, progress["reason"] = await _capture_home(
                source, page_size, max_pages
            )
            if not await _receive(source, owner, progress, page_size, max_pages):
                return progress
            if not captured and not progress["reason"]:
                return progress
            for _ in range(max_pages):
                if await asyncio.to_thread(
                    run_finite_local_worker,
                    _local,
                    source,
                    partial(owner.scan_page, limit=page_size),
                ):
                    break
            else:
                return progress

            def reserve(cursor):
                return reserve_device_sequence(
                    cursor,
                    (
                        source.server,
                        source.principal,
                        source.selection["dataset_id"],
                        source.device,
                    ),
                )

            for _ in range(max_pages * page_size):
                request = await asyncio.to_thread(
                    run_finite_local_worker,
                    _local,
                    source,
                    owner.next_request,
                    reserve,
                    getattr(source, "max_blob_bytes", None),
                )
                if request is None:
                    caught_up = (
                        captured
                        and not progress["reason"]
                        and await _receive(
                            source, owner, progress, page_size, max_pages
                        )
                    )
                    progress["complete"] = caught_up and not progress["reason"]
                    break
                if "attachments" in request.envelopes[0].payload:
                    await _upload_files(source, owner, request)
                with source.request() as client:
                    response = await client.push_sync_v2_envelopes(request)
                await asyncio.to_thread(
                    run_finite_local_worker,
                    _local,
                    source,
                    owner.acknowledge,
                    request,
                    response,
                )
                progress["sent"] += 1
    except ChatSyncHold as error:
        progress["reason"] = progress["reason"] or error.code
    except _ERRORS as error:
        progress["reason"] = _reason(error)
    return progress
