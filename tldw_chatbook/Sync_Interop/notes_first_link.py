"""Restartable first link between an enrolled home and a Database Notes owner."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
import sqlite3
from typing import Any, Literal

from pydantic import ValidationError

from tldw_chatbook.Backup_Recovery.activation import execution_scope
from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
from tldw_chatbook.Backup_Recovery.storage_admission import acquire_storage
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDBError
from tldw_chatbook.Notes.notes_first_link_store import (
    NotesFirstLinkCheckpointChanged,
    NotesFirstLinkState,
    NotesFirstLinkStore,
)
from tldw_chatbook.Notes.notes_publication import NotesPublication
from tldw_chatbook.tldw_api.exceptions import APIResponseError, AuthenticationError, TLDWAPIError

from .notes_first_link_remote import (
    NotesFirstLinkRemote,
    NotesRemoteHistoryError,
    NotesRemoteReviewStale,
)


@dataclass(frozen=True)
class NotesFirstLinkResult:
    """Progress after committed work. Review identifiers belong to the private caller."""

    phase: str
    complete: bool = False
    frontier: int | None = None
    remote_cursor: int = 0
    reason: str | None = None
    object_id: str | None = field(default=None, repr=False)
    review_token: str | None = field(default=None, repr=False)
    review_frontier: int | None = None


def api_block_reason(error: TLDWAPIError) -> str:
    """Classify server failures without retaining remote detail, identity or content."""
    if isinstance(error, AuthenticationError):
        return "permission_denied"
    if not isinstance(error, APIResponseError):
        return "server_unavailable"
    detail = (
        error.response_data.get("detail")
        if isinstance(error.response_data, dict)
        else None
    )
    code = (
        detail.get("error_code", detail.get("code"))
        if isinstance(detail, dict)
        else None
    )
    if not isinstance(code, str):
        code = None
    if code in {"notes_purge_recovery_unavailable", "notes_purge_cleanup_pending"}:
        return code
    if code == "notes_purge_replica_mismatch":
        return "replica_proof_unavailable"
    if code in {"device_revoked", "sync_device_revoked", "device_not_registered"}:
        return "device_revoked"
    if code in {
        "sync_quota_exceeded",
        "quota_exceeded",
        "payload_too_large",
    } or error.status_code in {413, 429, 507}:
        return "quota_exceeded"
    if error.status_code in {401, 403}:
        return "permission_denied"
    if error.status_code in {404, 405, 501}:
        return "server_upgrade_required"
    if code in {"notes_purge_scope_unverified", "notes_purge_unavailable"}:
        return "notes_purge_recovery_unavailable"
    return "server_unavailable"


def _result(
    state: NotesFirstLinkState | None, reason: str | None = None, **review: Any
) -> NotesFirstLinkResult:
    if state is None:
        return NotesFirstLinkResult("capture", reason=reason)
    return NotesFirstLinkResult(
        state.phase,
        reason is None and state.phase == "complete",
        state.frontier,
        state.remote_cursor,
        reason,
        **review,
    )


def _bounds(page_size: int, max_pages: int) -> None:
    if (
        type(page_size) is not int
        or not 1 <= page_size <= 100
        or type(max_pages) is not int
        or not 1 <= max_pages <= 1000
    ):
        raise ValueError("Invalid Notes first-link bounds")


@contextmanager
def _source(
    writer: NotesPublication, admit: Callable[[], bool]
) -> Iterator[Callable[[], None]]:
    """Retain the selected storage and credential until the last local commit."""
    roles = ("config", "runtime.sync_state", "db.chachanotes.primary")
    provider = writer.provider
    scope = writer.replica.scope[:2]
    with (
        acquire_storage(writer.path) as lease,
        execution_scope(roles, writer.path, retained=lease) as active,
        provider.sync_client_for_principal(*scope) as pinned,
    ):

        def check() -> None:
            lease.execution_context(writer.path)
            if (
                not active
                or writer.provider is not provider
                or not writer.is_attached()
                or writer._source_identity() != writer.identity
                or not admit()
                or not writer.publication_allowed()
            ):
                raise PermissionError("Notes first-link source changed")
            with provider.sync_client_for_principal(*scope) as current:
                if current is not pinned:
                    raise PermissionError("Notes first-link credential changed")

        check()
        yield check


class _FirstLink:
    def __init__(
        self,
        writer: NotesPublication,
        store: NotesFirstLinkStore,
        check: Callable[[], None],
        size: int,
        server_owner: str,
    ):
        self.writer = writer
        self.store = store
        self.remote = NotesFirstLinkRemote(
            writer, check_scope=check, server_owner_user_id=server_owner
        )
        self.check = check
        self.size = size
        self.scope = {
            "dataset_id": writer.replica.dataset_id,
            "device_id": writer.device_id,
        }

    @staticmethod
    async def authenticated_owner(
        writer: NotesPublication, check: Callable[[], None]
    ) -> str:
        """Bind the credential-scoped local owner to the home account returned by that credential."""
        check()
        with writer.provider.sync_client_for_principal(
            *writer.replica.scope[:2]
        ) as client:
            profile = await client.get_sync_v2_profile(device_id=writer.device_id)
        check()
        dataset, device, capabilities = (
            profile.dataset,
            profile.device,
            profile.capabilities,
        )
        if (
            not profile.profile_bootstrapped
            or not profile.user_id
            or not profile.user_id.strip()
            or device is None
            or not device.registered
            or device.device_id != writer.device_id
            or device.client_type != "chatbook"
            or dataset is None
            or dataset.scope != "personal"
            or not dataset.default_personal
            or dataset.client_family != "chatbook"
            or profile.active_dataset_id != writer.replica.dataset_id
            or dataset.dataset_id != writer.replica.dataset_id
            or dataset.encryption_policy != "server_trusted_v1"
            or "notes.note" not in dataset.domains
            or 1 not in capabilities.supported_adapter_versions.get("notes.note", ())
            or 1 not in capabilities.writable_adapter_versions.get("notes.note", ())
        ):
            raise PermissionError("Notes first-link enrollment changed")
        return profile.user_id

    def _check_page(self, page: Any, floor: int) -> str | None:
        if (page.dataset_id, page.device_id) != (
            self.scope["dataset_id"],
            self.scope["device_id"],
        ):
            return "inventory_scope_mismatch"
        if page.through_server_cursor < max(floor, self.receipt_cursor()):
            return "frontier_regressed"
        return None

    def receipt_cursor(self) -> int:
        return (
            self.writer.db.get_connection()
            .execute(
                """SELECT coalesce(max(server_cursor),0) FROM note_sync_replica_receipts
               WHERE server_profile_id=? AND authenticated_principal_id=? AND dataset_id=?""",
                self.writer.replica.scope,
            )
            .fetchone()[0]
        )

    def admit_page(
        self, state: NotesFirstLinkState, page: Any
    ) -> tuple[NotesFirstLinkState, int]:
        """Return the checkpoint and deliverable boundary for this authenticated page."""
        reason = self._check_page(page, 0)
        if reason:
            raise NotesRemoteHistoryError(reason)
        live = page.through_server_cursor
        floor = max(
            state.frontier or 0, state.remote_cursor, state.catch_up_frontier or 0
        )
        if live >= floor:
            return state, live
        retired = page.retired_through_server_cursor
        if retired is not None and retired >= floor:
            resumed = self.store.retarget_after_purge(state, live=live, retired=retired)
            if resumed is not None:
                return resumed, max(live, resumed.remote_cursor)
        raise NotesRemoteHistoryError("frontier_regressed")

    async def observe(self, offset: int, limit: int):
        """Inventory also verifies the live device, personal dataset and home ledger."""
        self.check()
        with self.writer.provider.sync_client_for_principal(
            *self.writer.replica.scope[:2]
        ) as client:
            page = await client.get_sync_v2_notes_first_link_inventory(
                **self.scope, offset=offset, limit=limit
            )
        self.check()
        return page

    async def capture(self, state: NotesFirstLinkState):
        self.check()
        with self.writer.provider.sync_client_for_principal(
            *self.writer.replica.scope[:2]
        ) as client:
            page = await client.capture_sync_v2_notes_first_link(
                **self.scope, after_note_id=state.capture_after, limit=self.size
            )
        self.check()
        state, through = self.admit_page(state, page)
        if (
            page.counts.total > self.size
            or not page.scan_complete
            and (
                page.counts.total != self.size
                or not page.next_after_note_id
                or state.capture_after is not None
                and page.next_after_note_id <= state.capture_after
            )
        ):
            return _result(state, "invalid_capture_page")
        if page.counts.held or page.counts.divergent:
            return _result(state, "server_notes_require_review")
        changes = {"capture_after": page.next_after_note_id}
        if state.phase == "capture":
            changes["frontier"] = through
            if page.scan_complete:
                changes["phase"] = "remote"
        else:
            changes["catch_up_frontier"] = through
            if page.scan_complete:
                changes.update(
                    phase="catch_up",
                    inventory_offset=0,
                    inventory_projected=0,
                    inventory_trashed=0,
                )
        return self.store.checkpoint(state, **changes)

    async def review(self, object_id: str, floor: int, *, max_pages: int):
        observation = await self.observe(0, 1)
        reason = self._check_page(observation, floor)
        if reason:
            raise NotesRemoteHistoryError(reason)
        frontier = observation.through_server_cursor
        try:
            review = await self.remote.review_collision(
                object_id=object_id,
                frontier=floor,
                limit=self.size,
                max_pages=max_pages,
            )
            return {**review, "frontier": floor}
        except NotesRemoteReviewStale:
            if frontier == floor:
                raise
            review = await self.remote.review_collision(
                object_id=object_id,
                frontier=frontier,
                limit=self.size,
                max_pages=max_pages,
            )
            return {**review, "frontier": frontier}

    async def pull(self, state: NotesFirstLinkState, frontier: int):
        page = await self.remote.apply_page(
            cursor=state.remote_cursor, frontier=frontier, limit=self.size
        )
        self.check()
        subject = (
            page.object_id
            if page.status == "held"
            and page.reason in ("note_identity_collision", "note_local_edit")
            else None
        )
        if page.cursor != state.remote_cursor or subject != state.review_object_id:
            state = self.store.checkpoint(
                state, remote_cursor=page.cursor, review_object_id=subject
            )
        if page.status == "held":
            if page.reason == "note_identity_collision" and page.object_id:
                # Open only a bounded review here. A larger history may be
                # reviewed explicitly without changing the delivery checkpoint.
                try:
                    review = await self.review(page.object_id, frontier, max_pages=1)
                except (NotesRemoteHistoryError, NotesRemoteReviewStale):
                    return _result(state, page.reason, object_id=page.object_id)
                return _result(
                    state,
                    page.reason,
                    object_id=page.object_id,
                    review_token=review["review_id"],
                    review_frontier=review["frontier"],
                )
            return _result(state, page.reason, object_id=page.object_id)
        if page.status == "complete" and state.phase == "remote":
            return self.store.checkpoint(state, phase="local")
        return state

    async def catch_up(self, state: NotesFirstLinkState):
        offset = state.inventory_offset
        if offset is not None:
            page = await self.observe(offset, self.size)
            previous_frontier = state.catch_up_frontier
            state, through = self.admit_page(state, page)
            if (
                page.counts.total > self.size
                or not page.scan_complete
                and (
                    page.counts.total != self.size
                    or page.next_offset != offset + self.size
                )
            ):
                return _result(state, "invalid_inventory")
            if page.counts.held or page.counts.divergent:
                return _result(state, "server_notes_require_review")
            if page.counts.untracked:
                return self.store.checkpoint(
                    state,
                    phase="recapture",
                    capture_after=None,
                    catch_up_frontier=through,
                )
            if offset and through != previous_frontier:
                # An offset belongs only to one unchanged inventory.
                return self.store.checkpoint(
                    state,
                    inventory_offset=0,
                    inventory_projected=0,
                    inventory_trashed=0,
                    catch_up_frontier=through,
                )
            return self.store.checkpoint(
                state,
                inventory_offset=page.next_offset,
                catch_up_frontier=through,
                inventory_projected=(state.inventory_projected if offset else 0)
                + page.counts.projected,
                inventory_trashed=(state.inventory_trashed if offset else 0)
                + page.counts.trashed,
            )
        if state.catch_up_frontier is None:
            raise ValueError("Missing Notes catch-up frontier")
        if state.remote_cursor < state.catch_up_frontier:
            return await self.pull(state, state.catch_up_frontier)
        page = await self.observe(max(state.inventory_projected - 1, 0), 1)
        state, through = self.admit_page(state, page)
        if page.counts.held or page.counts.divergent:
            return _result(state, "server_notes_require_review")
        if page.counts.untracked:
            return self.store.checkpoint(
                state,
                phase="recapture",
                capture_after=None,
                catch_up_frontier=through,
            )
        if not self.matches_tail(state, page, through):
            return self.store.checkpoint(
                state,
                inventory_offset=0,
                inventory_projected=0,
                inventory_trashed=0,
                catch_up_frontier=through,
            )
        state = self.store.finish_catch_up(state)
        return _result(state, state.local_hold) if state.local_hold else state

    @staticmethod
    def matches_tail(state: NotesFirstLinkState, page: Any, through: int) -> bool:
        # Asking for the *old last position* proves which side of that
        # position the end now falls on, including silent imports sorting
        # anywhere ahead of it. An empty inventory has no last row.
        return (
            through == state.catch_up_frontier
            and page.scan_complete
            and page.counts.total == int(state.inventory_projected > 0)
            and not (page.counts.untracked or page.counts.divergent or page.counts.held)
        )

    async def step(self, state: NotesFirstLinkState):
        if state.phase in {"capture", "recapture"}:
            return await self.capture(state)
        if state.phase == "remote":
            if state.frontier is None:
                raise ValueError("Missing initial Notes frontier")
            if state.remote_cursor == state.frontier:
                return self.store.checkpoint(state, phase="local")
            return await self.pull(state, state.frontier)
        if state.phase == "local":
            state = self.store.scan_local_page(state, self.size)
            return _result(state, state.local_hold) if state.local_hold else state
        if state.phase == "publish":
            outcome = await self.writer.push_next(check_scope=self.check)
            self.check()
            if outcome == "idle":
                return self.store.checkpoint(
                    state,
                    phase="catch_up",
                    inventory_offset=0,
                    catch_up_frontier=None,
                    inventory_projected=0,
                    inventory_trashed=0,
                )
            if outcome == "blocked":
                if self.remote.has_rejected_create():
                    # The other replica may have created this ID after our
                    # first cut. Inspect its accepted history before review.
                    return self.store.checkpoint(
                        state,
                        phase="catch_up",
                        inventory_offset=0,
                        inventory_projected=0,
                        inventory_trashed=0,
                        catch_up_frontier=None,
                    )
                return _result(state, "local_publication_requires_review")
            if outcome != "accepted":
                if outcome in {"quota_exceeded", "permission_denied", "device_revoked"}:
                    return _result(state, outcome)
                return _result(state, "publication_unavailable")
            return state
        if state.phase == "catch_up":
            return await self.catch_up(state)
        raise ValueError("Unknown Notes first-link phase")


async def run_notes_first_link(
    writer: NotesPublication,
    *,
    enrollment_revision: str,
    admit: Callable[[], bool],
    page_size: int = 50,
    max_pages: int = 100,
    reconcile_deletions: Callable[[], Awaitable[bool]] | None = None,
) -> NotesFirstLinkResult:
    """Advance bounded owner work. Re-enter with the same enrolled writer to resume.

    The caller attaches the product writer and supplies its current enrollment
    and publication admission. A returned reason leaves the affected page open.
    """
    _bounds(page_size, max_pages)
    if writer.deletion_recovery_only:
        return _result(None, "source_unavailable")
    state = None
    try:
        with _source(writer, admit) as check:
            if writer.requires_purge_reconciliation():
                if reconcile_deletions is None or not await reconcile_deletions():
                    return _result(None, "notes_purge_recovery_unavailable")
                check()
                reconcile_deletions = None
            store = NotesFirstLinkStore(writer, check_scope=check)
            # Fence ordinary dispatch and begin journaling *before* the first
            # network wait. No remote data can enter before account binding.
            state = store.start(enrollment_revision)
            if reconcile_deletions is not None:
                await reconcile_deletions()
                check()
            server_owner = await _FirstLink.authenticated_owner(writer, check)
            state = store.bind_server_owner(state, server_owner)
            run = _FirstLink(writer, store, check, page_size, server_owner)
            # Capture authenticates itself. Local-only phases and already
            # completed runs also require a live, still-enrolled home.
            if (
                state.phase not in {"capture", "recapture"}
                or state.frontier
                or state.catch_up_frontier
                or run.receipt_cursor()
            ):
                offset = (
                    max(state.inventory_projected - 1, 0)
                    if state.phase == "complete"
                    else 0
                )
                observation = await run.observe(offset, 1)
                state, through = run.admit_page(state, observation)
                if state.phase == "complete":
                    state = run.store.resume_completed(
                        state, recheck=not run.matches_tail(state, observation, through)
                    )
            for _ in range(max_pages):
                check()
                if state.phase == "complete":
                    break
                next_state = await run.step(state)
                if isinstance(next_state, NotesFirstLinkResult):
                    return next_state
                state = next_state
            return _result(state)
    except NotesFirstLinkCheckpointChanged:
        return _result(state, "checkpoint_changed")
    except NotesRemoteHistoryError as exc:
        return _result(state, str(exc))
    except TLDWAPIError as exc:
        return _result(state, api_block_reason(exc))
    except (
        RecoveryRequired,
        CharactersRAGDBError,
        sqlite3.Error,
        OSError,
        ValidationError,
        ValueError,
    ):
        return _result(state, "source_unavailable")


@contextmanager
def _private_review_errors() -> Iterator[None]:
    try:
        yield
    except (TLDWAPIError, TimeoutError, ValidationError):
        raise NotesRemoteHistoryError("notes_review_unavailable") from None


async def review_notes_first_link_collision(
    writer: NotesPublication,
    *,
    enrollment_revision: str,
    admit: Callable[[], bool],
    object_id: str,
    page_size: int = 100,
    max_pages: int = 1000,
    review_id: str | None = None,
    frontier: int | None = None,
    choice: Literal["adopt", "keep_both"] | None = None,
) -> dict[str, Any]:
    """Open the private comparison, or confirm the exact previously displayed decision."""
    _bounds(page_size, max_pages)
    if not isinstance(object_id, str) or not object_id:
        raise ValueError("Missing Notes review subject")
    with _private_review_errors(), _source(writer, admit) as check:
        store = NotesFirstLinkStore(writer, check_scope=check)
        state = store.get()
        if (
            state is None
            or state.enrollment_revision != enrollment_revision
            or state.phase not in {"remote", "catch_up"}
            or state.frontier is None
            or state.review_object_id != object_id
        ):
            raise PermissionError("Notes first-link review is unavailable")
        server_owner = await _FirstLink.authenticated_owner(writer, check)
        if state.server_owner_user_id != server_owner:
            raise PermissionError("Notes first-link account changed")
        run = _FirstLink(writer, store, check, page_size, server_owner)
        cut = state.frontier if state.phase == "remote" else state.catch_up_frontier
        if cut is None:
            raise PermissionError("Notes first-link review has no verified frontier")
        if choice is None:
            if review_id is not None or frontier is not None:
                raise ValueError("Invalid Notes review request")
            return await run.review(object_id, cut, max_pages=max_pages)
        if type(frontier) is not int or frontier < cut or not review_id:
            raise ValueError("Missing Notes review witness")
        return await run.remote.confirm_collision(
            object_id=object_id,
            frontier=frontier,
            review_id=review_id,
            choice=choice,
            limit=page_size,
            max_pages=max_pages,
        )
