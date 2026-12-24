"""Confirm a Notes deletion once and reconcile its independent authority before replay."""

from __future__ import annotations

import asyncio
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import secrets
import sqlite3
import stat
from threading import RLock
from typing import TYPE_CHECKING, Callable
from uuid import uuid4

from tldw_chatbook.tldw_api.exceptions import APIResponseError, TLDWAPIError
from tldw_chatbook.tldw_api.notes_purge import PurgeScope

if TYPE_CHECKING:
    from tldw_chatbook.Notes.notes_publication import NotesPublication

FEATURE = "notes.purge.v1"
PROOF_REGISTRATION = "notes_purge_device_proof_v1"
publication_attachment_lock = RLock()


def replica_proof(
    server: str,
    principal: str,
    device: str,
    *,
    create: bool = False,
    keyring_backend=None,
) -> str | None:
    """Read a device's independent proof. Only a fresh enrollment may create one."""
    if not all(
        isinstance(part, str) and part.strip() for part in (server, principal, device)
    ):
        return None
    name = hashlib.sha256(
        json.dumps([server, principal, device], separators=(",", ":")).encode()
    ).hexdigest()
    service = "tldw-chatbook-notes-replica-v1"
    try:
        if keyring_backend is None:
            import keyring
            from tldw_chatbook.runtime_policy.server_credentials import (
                is_secure_keyring_backend,
            )

            keyring_backend = keyring.get_keyring()
            if not is_secure_keyring_backend(keyring_backend):
                return None
        value = keyring_backend.get_password(service, name)
        if value is None and create:
            value = secrets.token_hex(32)
            keyring_backend.set_password(service, name, value)
            if keyring_backend.get_password(service, name) != value:
                return None
    except Exception:
        # A keyring exception can contain private backend diagnostics.
        return None
    if (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    ):
        return value
    return None


def enrollment_features(
    state,
    capability: dict,
    server: str,
    principal: str | None,
    device: str | None,
    *,
    create: bool,
) -> dict:
    """Advertise a non-exportable replica only when the OS retained its independent proof."""
    if (
        not principal
        or not device
        or capability.get("compatibility_flags", {}).get(PROOF_REGISTRATION) is not True
    ):
        return {}
    # Serialize first creation across processes competing to enroll this exact local identity.
    with state.transaction() as conn:
        conn.execute("BEGIN IMMEDIATE")
        proof = replica_proof(server, principal, device, create=create)
    if not proof:
        return {}
    return {
        "features": {
            FEATURE: {
                "version": 1,
                "available": True,
                "proof_sha256": hashlib.sha256(proof.encode("ascii")).hexdigest(),
            }
        }
    }


class PurgeUnavailable(RuntimeError):
    """Safe user-facing refusal without a Note body or credential."""


class _RestoredBindingMissing(PurgeUnavailable):
    """The product backup predates its locally recorded enrollment."""


def _verified_feature_scope(capability, dataset: str) -> dict | None:
    feature = capability.features.get(FEATURE) if capability is not None else None
    if not isinstance(feature, dict) or feature.get("available") is not True:
        return None
    if type(feature.get("version")) is not int or feature["version"] != 1:
        raise PurgeUnavailable("This Notes deletion protocol requires an upgrade.")
    scope = PurgeScope.model_validate(
        {
            "authority_id": feature.get("authority_id"),
            "owner_id": feature.get("owner_id"),
            "dataset_id": feature.get("dataset_id", dataset),
            "dataset_generation": feature.get("dataset_generation"),
        }
    ).model_dump()
    if scope["dataset_id"] != dataset:
        raise PurgeUnavailable("The selected Notes library changed.")
    return scope


@dataclass(frozen=True)
class NotesPurgeOffer:
    owner: NotesPurgeSync = field(repr=False)
    plan: dict = field(repr=False)
    local_id: str = field(repr=False)
    version: int | None
    key: str = field(default_factory=lambda: uuid4().hex, repr=False)


def _error_code(error: APIResponseError) -> str | None:
    data = error.response_data
    detail = data.get("detail") if isinstance(data, dict) else None
    return detail.get("error_code") if isinstance(detail, dict) else None


def _receipt_status(
    cursor: sqlite3.Cursor,
    scope_id: int,
    binding_id: int,
    sequence: int | None,
    *,
    include_decisions: bool,
) -> dict | None:
    """Select a receipt and its neighbours using the owner's (scope, sequence) index."""
    if sequence is None:
        receipt = cursor.execute(
            """SELECT barrier_sequence,purge_id FROM note_sync_purges WHERE scope_id=?
               ORDER BY barrier_sequence DESC LIMIT 1""",
            (scope_id,),
        ).fetchone()
        if include_decisions:
            pending = cursor.execute(
                """SELECT MAX(needs_review) FROM note_sync_purge_decisions
                   WHERE scope_id=? AND binding_id=?""",
                (scope_id, binding_id),
            ).fetchone()[0]
            if pending is not None:
                return {
                    "state": "review_required" if pending else "pending_home",
                    "older_sequence": receipt[0] if receipt else None,
                }
    else:
        if type(sequence) is not int or not 1 <= sequence < 2**63:
            raise ValueError("Invalid Notes deletion receipt sequence")
        receipt = cursor.execute(
            "SELECT barrier_sequence,purge_id FROM note_sync_purges WHERE scope_id=? AND barrier_sequence=?",
            (scope_id, sequence),
        ).fetchone()
    if receipt is None:
        return None
    sequence, purge_id = receipt
    older, newer = cursor.execute(
        """SELECT (SELECT MAX(barrier_sequence) FROM note_sync_purges WHERE scope_id=? AND barrier_sequence<?),
                  (SELECT MIN(barrier_sequence) FROM note_sync_purges WHERE scope_id=? AND barrier_sequence>?)""",
        (scope_id, sequence, scope_id, sequence),
    ).fetchone()
    return {
        "state": "accepted",
        "purge_id": purge_id,
        "barrier_sequence": sequence,
        "older_sequence": older,
        "newer_sequence": newer,
    }


def offline_receipt_status(service, db, sequence: int | None) -> dict | None:
    """Read only a uniquely attributed device's receipts while the server provider is disconnected."""
    from tldw_chatbook.DB.base_db import operation_owned_connection

    state = service.state_repository
    if service.client_provider is not None or state is None:
        return None
    source = db.db_path.stat()
    # ``read_only``: see for_library_database.
    with (
        operation_owned_connection(db, read_only=True),
        db.transaction() as cursor,
    ):
        if getattr(db._local, "notes_restore_gate", None) is not None:
            return None
        verified = {
            (
                r["server_profile_id"],
                r["authenticated_principal_id"],
                r["dataset_id"],
                r["device_id"],
            ): r
            for r in cursor.execute(
                """SELECT s.scope_id,b.binding_id,b.server_profile_id,b.authenticated_principal_id,b.dataset_id,b.device_id
                   FROM note_sync_purge_scopes s JOIN note_sync_publish_bindings b
                   USING (server_profile_id,authenticated_principal_id,dataset_id)
                   WHERE b.device_id=s.verified_device_id AND b.source_dev=s.verified_dev AND b.source_ino=s.verified_ino
                   AND s.verified_dev=? AND s.verified_ino=?""",
                (source.st_dev, source.st_ino),
            )
        }
        if not verified:
            return None
        state_path = state.db_path
        if not state_path or (
            str(state_path) != ":memory:" and not Path(state_path).is_file()
        ):
            return None
        profiles = _native_profiles(state)
        matches = []
        for profile in profiles:
            identity = tuple(
                profile[k]
                for k in (
                    "server_profile_id",
                    "authenticated_principal_id",
                    "dataset_id",
                    "device_id",
                )
            )
            if identity in verified and _trusted_notes_enrollment(profile):
                matches.append(verified[identity])
        if (
            len(matches) != 1
            or service.client_provider is not None
            or service.state_repository is not state
        ):
            return None
        row = matches[0]
        return _receipt_status(
            cursor, row["scope_id"], row["binding_id"], sequence, include_decisions=True
        )


def _trusted_notes_enrollment(profile: dict) -> bool:
    metadata = profile.get("dry_run_metadata") or {}
    return bool(
        profile.get("device_id")
        and profile.get("profile_mode") == "local_first_sync"
        and metadata.get("encryption_policy") == "server_trusted_v1"
        and "notes.note" in metadata.get("domains", ())
    )


def _native_profiles(state) -> list[dict]:
    from .manual_database_notes import native_notes_profile

    return [
        native_notes_profile(profile) for profile in state.list_sync_v2_profile_states()
    ]


class NotesPurgeSync:
    def __init__(
        self,
        writer: NotesPublication,
        *,
        state_repository,
        workspace_scope: str | None,
        admit: Callable[[], bool],
        read_proof: Callable[[], str | None] | None = None,
        cleanup_local: Callable[[str], None] | None = None,
        recovery_scope: dict | None = None,
    ):
        self.writer = writer
        self.state = state_repository
        self.workspace = workspace_scope
        self.admit = admit
        self.read_proof = read_proof or (
            lambda: replica_proof(*writer.replica.scope[:2], writer.device_id)
        )
        self.cleanup_local = cleanup_local or self._clean_selected_projection
        self.removed_local_ids: set[str] = set()
        self.recovery_scope = recovery_scope

    def _clean_selected_projection(self, local_id: str) -> None:
        from tldw_chatbook.config import (
            get_chachanotes_db_path,
            get_notes_sync_state_db_path,
        )
        from tldw_chatbook.Notes.notes_device_state_store import NotesDeviceStateStore
        from tldw_chatbook.RAG_Search.ingestion_indexing import (
            remove_purged_note_projection,
        )

        selected = get_chachanotes_db_path().stat()
        if (selected.st_dev, selected.st_ino) != self.writer.identity:
            raise PurgeUnavailable(
                "Select this Notes library's local indexes to finish deletion."
            )
        state_path = get_notes_sync_state_db_path()
        try:
            file_mode = state_path.stat().st_mode
        except FileNotFoundError:
            pass
        else:
            if not stat.S_ISREG(file_mode):
                raise PurgeUnavailable(
                    "The file-sync database must be available before acknowledging deletion."
                )
            with closing(NotesDeviceStateStore(state_path)) as state:
                state.purge_database_note(local_id)
        remove_purged_note_projection(local_id, strict=True)

    @contextmanager
    def _source(self):
        from .notes_first_link import _source

        with _source(self.writer, self.admit) as check:
            with self.writer.provider.sync_client_for_principal(
                *self.writer.replica.scope[:2]
            ) as client:
                yield client, check

    async def _scope(self, client, check) -> dict | None:
        dataset = self.writer.replica.dataset_id
        read = getattr(client, "get_sync_v2_capabilities", None)
        capability = await read(dataset_id=dataset) if callable(read) else None
        check()
        scope = _verified_feature_scope(capability, dataset)
        if self.recovery_scope is not None and scope != self.recovery_scope:
            raise PurgeUnavailable(
                "The original home deletion authority is unavailable."
            )
        if scope is None:
            with self.writer.db.transaction() as cursor:
                retained = cursor.execute(
                    """SELECT 1 FROM note_sync_purge_scopes WHERE server_profile_id=?
                       AND authenticated_principal_id=? AND dataset_id=?""",
                    self.writer.replica.scope,
                ).fetchone()
            if retained:
                raise PurgeUnavailable(
                    "The enrolled Notes deletion ledger is unavailable."
                )
            return None
        return scope

    async def _proof(self) -> str:
        proof = await asyncio.to_thread(self.read_proof)
        if not proof:
            raise PurgeUnavailable(
                "This device needs a verified Notes enrollment to receive permanent deletions."
            )
        return proof

    def _store(self, scope, check):
        from tldw_chatbook.Notes.notes_purge_store import NotesPurgeStore

        return NotesPurgeStore(self.writer, scope, check_scope=check)

    def _verify_trash(self, note_id: str, version: int | None):
        if version is None:
            return
        with self.writer.db.transaction() as cursor:
            self.writer._check_owner(cursor)
            row = cursor.execute(
                "SELECT version,deleted FROM notes WHERE id=?", (note_id,)
            ).fetchone()
            if not row or row["version"] != version or not row["deleted"]:
                raise PurgeUnavailable(
                    "The selected Trash entry changed. Open it again to review."
                )

    async def preview(
        self, local_id: str, *, version: int | None = None
    ) -> NotesPurgeOffer:
        """Obtain the immutable home plan without recording consent or deleting anything."""
        if self.writer.deletion_recovery_only:
            raise PurgeUnavailable("Complete Notes enrollment before deleting from this restored library.")
        with self._source() as (client, check):
            scope = await self._scope(client, check)
            if not scope:
                raise PurgeUnavailable(
                    "This home has not enabled cross-device Notes deletion."
                )
            proof = await self._proof()
            check()
            self._verify_trash(local_id, version)
            store = self._store(scope, check)
            try:
                items = store.preview_items([local_id])
            except (ValueError, PermissionError):
                raise PurgeUnavailable(
                    "This Note needs a verified first link or identity review before it can be deleted across devices."
                ) from None
            try:
                plan = await client.preview_notes_purge(
                    body={
                        "scope": scope,
                        "origin_device_id": self.writer.device_id,
                        "items": items,
                    },
                    proof=proof,
                )
            except APIResponseError as error:
                reasons = {
                    "notes_purge_scope_unverified": "The home could not verify ownership of the Note and its linked data.",
                    "notes_purge_peer_unsupported": "An enrolled device needs a Notes sync upgrade before cross-device deletion.",
                    "notes_purge_plan_changed": "The Note changed on the home server. Sync and review it again.",
                    "notes_purge_recovery_unavailable": "The home is waiting for recovery of its deletion ledger.",
                    "notes_purge_replica_mismatch": "This device needs verified re-enrollment before deleting across devices.",
                }
                message = reasons.get(_error_code(error))
                if message:
                    raise PurgeUnavailable(message) from None
                raise
            check()
            self._verify_trash(local_id, version)
            return NotesPurgeOffer(self, plan, local_id, version)

    async def latest_status(
        self, *, barrier_sequence: int | None = None
    ) -> dict | None:
        """Read the latest decision or a selected accepted receipt and its adjacent sequences."""
        with self._source() as (client, check):
            with self.writer.db.transaction() as cursor:
                row = cursor.execute(
                    """SELECT scope_id,authority_id,owner_id,dataset_id,dataset_generation
                       FROM note_sync_purge_scopes WHERE server_profile_id=?
                       AND authenticated_principal_id=? AND dataset_id=?""",
                    self.writer.replica.scope,
                ).fetchone()
                if row is None:
                    return None
                result = _receipt_status(
                    cursor,
                    row["scope_id"],
                    self.writer.binding_id,
                    barrier_sequence,
                    include_decisions=getattr(
                        self.writer.db._local, "notes_restore_gate", None
                    )
                    is None,
                )
            if result is None or result["state"] != "accepted":
                return result
            try:
                proof = await self._proof()
                check()
                status = await client.get_notes_purge_status(
                    purge_id=result["purge_id"],
                    dataset_id=self.writer.replica.dataset_id,
                    device_id=self.writer.device_id,
                    proof=proof,
                )
                if status.get("scope") is None or status["scope"] == {
                    key: row[key]
                    for key in (
                        "authority_id",
                        "owner_id",
                        "dataset_id",
                        "dataset_generation",
                    )
                }:
                    result["status"] = status
            except (TLDWAPIError, OSError, TimeoutError, PurgeUnavailable):
                pass
            check()
            return result

    async def confirm(self, offer: NotesPurgeOffer) -> dict:
        """Remember this exact decision before contacting the home, including across a lost reply."""
        if offer.owner is not self or self.writer.deletion_recovery_only:
            raise PurgeUnavailable("The selected Notes source changed.")
        with self._source() as (client, check):
            scope = offer.plan["scope"]
            store = self._store(scope, check)
            self._verify_trash(offer.local_id, offer.version)
            decision = store.confirm(offer.plan, idempotency_key=offer.key)
            outcome = {"state": "pending_home"}
            try:
                proof = await self._proof()
                check()
                outcome = await self._submit(
                    client, store, scope, decision, proof, check
                )
                if outcome["state"] == "accepted":
                    await self._ack(client, store, scope, proof, check)
                    outcome["status"] = await client.get_notes_purge_status(
                        purge_id=outcome["purge_id"],
                        dataset_id=scope["dataset_id"],
                        device_id=self.writer.device_id,
                        proof=proof,
                    )
                    check()
                return outcome
            except (TLDWAPIError, OSError, TimeoutError):
                return outcome
            except Exception:
                if outcome["state"] == "accepted":
                    # The independent decision is final even if local cleanup or the
                    # status reader failed. The next poll retries the outstanding receipt.
                    return outcome
                raise

    async def _submit(self, client, store, scope, decision, proof, check) -> dict:
        check()
        key = decision["idempotency_key"]
        try:
            receipt = await client.commit_notes_purge(
                body=decision["body"],
                proof=proof,
                idempotency_key=key,
                scope=scope,
                selected=decision["items"],
            )
        except APIResponseError as error:
            check()
            if _error_code(error) == "notes_purge_plan_changed":
                try:
                    plan = await client.preview_notes_purge(
                        body=decision["preview_body"], proof=proof
                    )
                except APIResponseError as changed:
                    if _error_code(changed) not in {
                        "notes_purge_plan_changed",
                        "notes_purge_peer_unsupported",
                        "notes_purge_scope_conflict",
                        "notes_purge_scope_unverified",
                        "sync_resource_not_found",
                    }:
                        raise
                    check()
                    store.require_review(key)
                    return {"state": "review_required"}
                check()
                if plan["consent_id"] == decision["body"]["consent_id"]:
                    store.renew_decision(key, plan)
                    return {"state": "pending_home"}
                store.require_review(key)
                return {"state": "review_required"}
            if _error_code(error) in {
                "notes_purge_peer_unsupported",
                "notes_purge_scope_conflict",
                "notes_purge_scope_unverified",
                "sync_resource_not_found",
                "sync_idempotency_conflict",
            }:
                store.require_review(key)
                return {"state": "review_required"}
            raise
        check()
        self.removed_local_ids.update(store.mark_committed(key, receipt["barrier"]))
        return {"state": "accepted", "purge_id": receipt["purge_id"]}

    async def _ack(self, client, store, scope, proof, check, *, replay=None) -> None:
        from ..Backup_Recovery.participants import run_finite_local_worker

        for barrier in store.pending_acks() if replay is None else replay:
            check()
            identities = store.cleanup_ids(barrier["purge_id"])
            self.state.discard_confirmed_note_history(
                server_profile_id=self.writer.replica.scope[0],
                authenticated_principal_id=self.writer.replica.scope[1],
                workspace_scope=self.workspace,
                dataset_id=scope["dataset_id"],
                note_ids=[wire for wire, _ in identities],
            )
            for _, local_id in identities:
                if local_id is not None:
                    await asyncio.to_thread(
                        run_finite_local_worker, self.cleanup_local, local_id
                    )
                    check()
            await client.ack_notes_purge(
                body={
                    "scope": scope,
                    "device_id": self.writer.device_id,
                    "device_incarnation": hashlib.sha256(
                        proof.encode("ascii")
                    ).hexdigest(),
                    "purge_id": barrier["purge_id"],
                    "barrier_sequence": barrier["barrier_sequence"],
                    "result": "owner_applied",
                },
                proof=proof,
            )
            check()
            store.mark_acked(barrier["purge_id"], barrier["barrier_sequence"])

    async def reconcile(self) -> bool:
        """Install and acknowledge the independent feed before content replay or upload."""
        with self._source() as (client, check):
            scope = await self._scope(client, check)
            if scope is None:
                return False
            proof = await self._proof()
            check()
            store = self._store(scope, check)
            await self._ack(client, store, scope, proof, check)
            through = None
            for _ in range(1000):
                after = store.watermark()
                page = await client.get_notes_purge_barriers(
                    scope=scope,
                    device_id=self.writer.device_id,
                    proof=proof,
                    after=after,
                    through=through,
                )
                check()
                through = page["through"]
                acknowledged = page.get("acknowledged_through", after)
                if acknowledged < after:
                    # A restored home may have lost its ACK while this replica retained
                    # its durable receipt. Re-read the authoritative page before re-ACKing.
                    repair = await client.get_notes_purge_barriers(
                        scope=scope,
                        device_id=self.writer.device_id,
                        proof=proof,
                        after=acknowledged,
                        through=after,
                    )
                    check()
                    if not repair["barriers"]:
                        raise PurgeUnavailable(
                            "Home could not recover the original deletion receipts."
                        )
                    for barrier in repair["barriers"]:
                        self.removed_local_ids.update(store.apply_barrier(barrier))
                    await self._ack(
                        client, store, scope, proof, check, replay=repair["barriers"]
                    )
                    through = None
                    continue
                for barrier in page["barriers"]:
                    self.removed_local_ids.update(store.apply_barrier(barrier))
                await self._ack(client, store, scope, proof, check)
                store.advance_watermark(after, page["next_after"])
                if page["has_more"]:
                    continue
                # On a multi-page scan the feed may have advanced after the original cut.
                # Reopen at the installed watermark before admitting the recovered owner.
                if after < through:
                    through = None
                    continue
                store.finish_reconciliation(through)
                break
            else:
                raise PurgeUnavailable(
                    "More Notes deletions must be reconciled before sync."
                )
            if not self.writer.deletion_recovery_only:
                for decision in store.pending():
                    await self._submit(client, store, scope, decision, proof, check)
            await self._ack(client, store, scope, proof, check)
            return True


async def for_verified_library(service, db, *, check_unlinked=False):
    """Select a known native account or recover its independently witnessed enrollment."""
    from ..Backup_Recovery.participants import run_finite_local_worker

    try:
        return await asyncio.to_thread(
            run_finite_local_worker,
            for_library_database,
            service,
            db,
            check_unlinked=check_unlinked,
        )
    except _RestoredBindingMissing:
        pass
    provider = service.client_provider
    if provider is None:
        raise PurgeUnavailable("Reconnect the original home to recover these Notes.")
    service._enforce("sync.v2.restore_manifest.observe.server")
    profiles = await asyncio.to_thread(_native_profiles, service.state_repository)
    candidates = []
    for profile in profiles:
        if not _trusted_notes_enrollment(profile):
            continue
        server, principal, dataset = (
            profile[k]
            for k in ("server_profile_id", "authenticated_principal_id", "dataset_id")
        )
        try:
            with provider.sync_client_for_principal(server, principal) as client:
                capability = await client.get_sync_v2_capabilities(dataset_id=dataset)
        except (ValueError, PermissionError):
            continue
        scope = _verified_feature_scope(capability, dataset)
        if scope is not None and await asyncio.to_thread(
            _witness_matches, db.db_path, server, principal, scope
        ):
            candidates.append((server, principal, scope))
    if len(candidates) != 1:
        raise PurgeUnavailable(
            "The original home enrollment could not be verified for these restored Notes."
        )
    return await asyncio.to_thread(
        run_finite_local_worker,
        for_library_database,
        service,
        db,
        check_unlinked=check_unlinked,
        recovered=candidates[0],
    )


def _witnesses(path: Path) -> dict:
    from tldw_chatbook.Notes.notes_purge_restore import witness_store

    source, device = witness_store(path)
    with closing(device):
        return device.deletion_witnesses(source)


def _witness_matches(path: Path, server: str, principal: str, scope: dict) -> bool:
    from tldw_chatbook.Notes.notes_purge_restore import witness_scope

    return witness_scope(
        dict(scope, server_profile_id=server, authenticated_principal_id=principal)
    ) in _witnesses(path)


def for_library_database(service, db, *, check_unlinked=False, recovered=None):
    """Reattach only to the Notes database and account that recorded the original publication."""
    from tldw_chatbook.DB.base_db import operation_owned_connection

    from .sync_state_repository import automatic_profile_worker

    # A pool thread that keeps its Notes connection stops a backup or restore from
    # pausing the app (admission_timeout). Not run_owned_db_call: inside its counted
    # Notes operation, a linked library may not open the sync state store.
    # ``read_only`` only skips the TRUNCATE checkpoint at the close, which would fail
    # another connection's open write (N-24). The writes made here stay safe without
    # it: see CharactersRAGDB.retire_finite_worker_connection.
    with (
        automatic_profile_worker(),
        publication_attachment_lock,
        operation_owned_connection(db, read_only=True),
    ):
        return _selected_library(
            service, db, check_unlinked=check_unlinked, recovered=recovered
        )


def _recovery_admission(service, writer, profile: dict, selection: dict, enrolled):
    """Keep restoration tied to its original home and recipient throughout the deletion feed."""
    from tldw_chatbook.Notes.notes_purge_restore import restored_generation

    state, provider = service.state_repository, service.client_provider
    server, principal, _ = writer.replica.scope
    workspace = profile["workspace_scope"]
    generation = restored_generation()

    def admit() -> bool:
        if (
            service.state_repository is not state
            or service.client_provider is not provider
            or restored_generation() != generation
            or not enrolled()
        ):
            return False
        guard = service.manual_notes_scope_is_current
        if guard is not None and not guard(writer.db, server, principal, workspace):
            return False
        current = state.get_sync_v2_profile_state(
            server_profile_id=server,
            authenticated_principal_id=principal,
            workspace_scope=workspace,
        )
        credential = getattr(provider, "notes_capture_identity", None)
        return bool(
            current
            and current["updated_at"] == selection.get("enrollment_revision")
            and current["device_id"] == selection.get("device_id")
            and current["dataset_id"] == selection.get("enrolled_dataset_id")
            and current["dry_run_metadata"].get("manual_database_notes") == selection
            and (credential(server, principal) if callable(credential) else None)
            == selection.get("credential_binding")
        )

    return admit


def _selected_library(service, db, *, check_unlinked, recovered):
    from tldw_chatbook.Notes.notes_publication import NotesPublication
    from tldw_chatbook.Notes.notes_replica_repository import NotesReplicaRepository

    with db.transaction() as cursor:
        sources = {
            tuple(r)
            for r in cursor.execute(
                """SELECT server_profile_id,authenticated_principal_id,dataset_id FROM note_sync_publish_bindings
               UNION SELECT server_profile_id,authenticated_principal_id,dataset_id FROM note_sync_purge_scopes"""
            )
        }
        quarantined = getattr(db._local, "notes_restore_gate", None) is not None
        if not quarantined:
            sources.update(
                tuple(r)
                for r in cursor.execute(
                    "SELECT DISTINCT server_profile_id,authenticated_principal_id,dataset_id FROM note_sync_replica_heads"
                )
            )
        unbound_restore = (
            quarantined
            and not cursor.execute(
                "SELECT 1 FROM note_sync_purge_scopes UNION ALL SELECT 1 FROM note_sync_first_links LIMIT 1"
            ).fetchone()
        )
        if unbound_restore and _witnesses(db.db_path):
            if recovered is None:
                raise _RestoredBindingMissing(
                    "Verify the original home for this restored Notes library."
                )
            server, principal, recovered_scope = recovered
            claimed = (server, principal, recovered_scope["dataset_id"])
            if (sources and claimed not in sources) or not _witness_matches(
                db.db_path, server, principal, recovered_scope
            ):
                raise PurgeUnavailable(
                    "The restored Notes enrollment changed. Retry reconciliation."
                )
            sources = {claimed}
        elif recovered is not None:
            raise PurgeUnavailable(
                "The restored Notes enrollment changed. Retry reconciliation."
            )
    if not sources:
        if quarantined:
            raise PurgeUnavailable(
                "Select the original home account to reconcile this restored Notes library."
            )
        if check_unlinked:
            path = getattr(service.state_repository, "db_path", None)
            if path and (str(path) == ":memory:" or Path(path).is_file()):
                for profile in service.state_repository.list_sync_v2_profile_states():
                    metadata = profile.get("dry_run_metadata") or {}
                    if (
                        profile.get("profile_mode") == "local_first_sync"
                        and profile.get("dataset_id")
                        and "notes.note" in metadata.get("domains", [])
                    ):
                        raise PurgeUnavailable(
                            "Complete first link for these Notes before deleting across devices."
                        )
        return None
    profiles = _native_profiles(service.state_repository)
    candidates = [
        r
        for r in profiles
        if (r["server_profile_id"], r["authenticated_principal_id"], r["dataset_id"])
        in sources
        and r.get("device_id")
    ]
    provider = service.client_provider
    if len(candidates) > 1 and provider is not None:
        active = []
        for candidate in candidates:
            try:
                with provider.sync_client_for_principal(
                    candidate["server_profile_id"],
                    candidate["authenticated_principal_id"],
                ):
                    pass
            except (ValueError, PermissionError):
                continue
            active.append(candidate)
        candidates = active
    if len(candidates) != 1 or provider is None:
        raise PurgeUnavailable(
            "Select the original enrolled Notes library and account to continue."
        )
    profile = candidates[0]
    scope = (
        profile["server_profile_id"],
        profile["authenticated_principal_id"],
        profile["dataset_id"],
    )
    device = profile["device_id"]
    selection = (profile.get("dry_run_metadata") or {}).get("manual_database_notes")
    deletion_recovery = False
    source_identity = None
    recovery_scope = recovered[2] if recovered is not None else None
    if selection is not None:
        from tldw_chatbook.Notes.notes_purge_restore import restored_generation

        if not isinstance(selection, dict) or selection.get("domain") != "notes.note":
            raise PurgeUnavailable("The selected Database Notes enrollment changed.")
        pinned_scope = PurgeScope.model_validate(
            selection.get("purge_scope")
        ).model_dump()
        if pinned_scope["dataset_id"] != scope[2] or (
            recovery_scope is not None and pinned_scope != recovery_scope
        ):
            raise PurgeUnavailable("The original home deletion authority changed.")
        recovery_scope = pinned_scope
        source = db.db_path.stat()
        source_identity = source.st_dev, source.st_ino
        generation = restored_generation()
        deletion_recovery = (
            quarantined
            or selection.get("source_identity") != list(source_identity)
            or selection.get("storage_generation") != generation
        )
        if deletion_recovery and not quarantined:
            # Continue later polls only after the witnessed feed verified this recipient
            # on this exact restored product. An arbitrary replacement does not qualify.
            with db.transaction() as cursor:
                if not cursor.execute(
                    """SELECT 1 FROM note_sync_purge_scopes WHERE server_profile_id=?
                       AND authenticated_principal_id=? AND dataset_id=? AND authority_id=? AND owner_id=?
                       AND dataset_generation=? AND verified_dev=? AND verified_ino=?
                       AND verified_generation=? AND verified_device_id=?""",
                    (
                        *scope,
                        pinned_scope["authority_id"],
                        pinned_scope["owner_id"],
                        pinned_scope["dataset_generation"],
                        source.st_dev,
                        source.st_ino,
                        generation,
                        device,
                    ),
                ).fetchone():
                    raise PurgeUnavailable(
                        "The restored Notes deletion feed requires verification."
                    )
    if selection is not None and not deletion_recovery:
        if not service.reattach_manual_database_notes(
            db,
            server_profile_id=scope[0],
            authenticated_principal_id=scope[1],
            workspace_scope=profile["workspace_scope"],
        ):
            raise PurgeUnavailable(
                "Select the original Database Notes library and account."
            )
        writer = db._notes_publication
        _, admit = service._notes_first_link_authority(
            writer, profile["workspace_scope"]
        )
        return NotesPurgeSync(
            writer,
            state_repository=service.state_repository,
            workspace_scope=profile["workspace_scope"],
            admit=admit,
            recovery_scope=recovery_scope,
        )
    writer = getattr(
        db,
        "_notes_deletion_recovery" if deletion_recovery else "_notes_publication",
        None,
    )
    needs_attachment = (
        writer is None
        or (writer.replica.scope, writer.device_id, writer.provider)
        != (scope, device, provider)
        or (deletion_recovery and writer.identity != source_identity)
    )
    if needs_attachment:
        replica = NotesReplicaRepository(
            db,
            server_profile_id=scope[0],
            authenticated_principal_id=scope[1],
            dataset_id=scope[2],
        )
        # This handle may reattach to an already selected source to erase and acknowledge
        # a barrier. Content enrollment and the first-link decision have their own owners.
        writer = NotesPublication(
            replica,
            device_id=device,
            client_provider=provider,
            publication_allowed=lambda: True,
            deletion_recovery_only=deletion_recovery,
        )
    _, admit = service._notes_first_link_authority(writer, profile["workspace_scope"])
    if deletion_recovery:
        admit = _recovery_admission(service, writer, profile, selection, admit)
    if needs_attachment:
        if not admit():
            raise PurgeUnavailable("The selected Notes enrollment changed.")
        with db.transaction() as cursor:
            owned = cursor.execute(
                """SELECT device_id,source_dev,source_ino FROM note_sync_publish_bindings
                WHERE server_profile_id=? AND authenticated_principal_id=? AND dataset_id=?""",
                scope,
            ).fetchall()
        if (not owned and recovered is None) or (
            device not in {r[0] for r in owned}
            and not writer.requires_purge_reconciliation()
        ):
            raise PurgeUnavailable(
                "Complete first link on this device before deleting across devices."
            )
        writer.publication_allowed = admit
        writer.attach_writer(last_server_sequence=0)
    return NotesPurgeSync(
        writer,
        state_repository=service.state_repository,
        workspace_scope=profile["workspace_scope"],
        admit=admit,
        recovery_scope=recovery_scope,
    )
