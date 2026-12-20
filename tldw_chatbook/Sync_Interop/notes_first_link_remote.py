"""Read and apply one enrolled Notes stream through a fixed server watermark."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
import sqlite3
from typing import Any, Literal, TYPE_CHECKING
from urllib.parse import quote

from pydantic import ValidationError

from tldw_chatbook.Backup_Recovery.activation import execution_scope
from tldw_chatbook.Backup_Recovery.storage_admission import acquire_storage
from tldw_chatbook.Notes.notes_collision_review import NotesCollisionReview
from tldw_chatbook.Notes.notes_first_link_reservation import (
    FirstLinkCreate,
    reviewable_create,
)
from tldw_chatbook.Notes.notes_replica_repository import NotesReplicaRepository
from tldw_chatbook.Sync_Interop.validation import (
    normalize_pulled_notes_payload,
    validate_pulled_response_scope,
)
from tldw_chatbook.tldw_api.exceptions import APIResponseError, TLDWAPIError
from tldw_chatbook.tldw_api.sync_schemas import (
    SyncV2Envelope,
    SyncV2NotesFirstLinkInventoryPage,
    SyncV2PullResponse,
)

if TYPE_CHECKING:
    from tldw_chatbook.Notes.notes_publication import NotesPublication
    from tldw_chatbook.tldw_api import TLDWAPIClient

_MAX_CURSOR = 2**63 - 1
_SOURCE_OWNERS = ("config", "runtime.sync_state", "db.chachanotes.primary")


class NotesRemoteHistoryError(ValueError):
    """The admitted stream could not prove a complete, bounded prefix."""


class NotesRemoteReviewStale(NotesRemoteHistoryError):
    """The server has a later revision of the object offered for review."""


@dataclass(frozen=True)
class RemoteNotesPage:
    """A safe resume cursor and, on a hold, the first unresolved object."""

    cursor: int
    status: Literal["progress", "complete", "held"]
    reason: str | None = None
    object_id: str | None = field(default=None, repr=False)


def _bounds(cursor: int, frontier: int, limit: int) -> None:
    if (
        type(cursor) is not int
        or type(frontier) is not int
        or not 0 <= cursor <= frontier <= _MAX_CURSOR
        or type(limit) is not int
        or not 1 <= limit <= 100
    ):
        raise ValueError("invalid_notes_history_bounds")


def _progress(page: SyncV2PullResponse, last: int, frontier: int) -> RemoteNotesPage:
    if last == frontier:
        return RemoteNotesPage(last, "complete")
    # The capture/inventory watermark names a real Notes envelope. Exhaustion
    # or a later event cannot stand in for delivery of that exact final event.
    continuation = int(page.next_cursor)
    if continuation >= frontier or not page.has_more:
        return RemoteNotesPage(last, "held", "notes_history_blocked")
    # The authenticated v1 continuation can span superseded rows. The server
    # stops it before a materialization blocker; unrelated domains leave gaps.
    return RemoteNotesPage(continuation, "progress")


class NotesFirstLinkRemote:
    """Carry source and credential admission across network reads and owner commits."""

    def __init__(
        self,
        publication: NotesPublication,
        *,
        check_scope: Callable[[], None],
        server_owner_user_id: str | None = None,
    ) -> None:
        """Use the verified home profile's raw user ID and keep the local principal as receipt owner."""
        self.writer = publication
        bound = publication.replica
        self.owner = NotesReplicaRepository(
            bound.db,
            server_profile_id=bound.scope[0],
            authenticated_principal_id=bound.scope[1],
            dataset_id=bound.dataset_id,
            dependencies_present=bound.dependencies_present,
            server_owner_user_id=bound.server_owner_user_id
            if server_owner_user_id is None
            else server_owner_user_id,
        )
        self.check_scope = check_scope

    @contextmanager
    def _source(self) -> Iterator[Callable[[], None]]:
        path = self.writer.path
        with (
            acquire_storage(path) as lease,
            execution_scope(_SOURCE_OWNERS, path, retained=lease) as allowed,
        ):
            if not allowed:
                raise PermissionError("notes_source_unavailable")

            def check() -> None:
                lease.execution_context(path)
                self.check_scope()
                if (
                    self.writer.identity is None
                    or self.writer._source_identity() != self.writer.identity
                    or getattr(self.writer.db, "_notes_publication", None)
                    is not self.writer
                    or not self.writer.publication_allowed()
                ):
                    raise PermissionError("notes_source_changed")

            check()
            yield check

    def _trusted_origin(self, event: SyncV2Envelope) -> bool:
        if not isinstance(event.device_id, str) or not event.device_id.strip():
            return False
        meta = event.routing_metadata
        if event.device_id == "server-origin":
            return (
                meta.get("origin") == "server"
                and meta.get("server_device_id") == event.device_id
                and meta.get("server_owner_user_id") == self.owner.server_owner_user_id
            )
        return (
            meta.get("origin") != "server"
            and "server_device_id" not in meta
            and "server_owner_user_id" not in meta
        )

    def _reservation(
        self, check: Callable[[], None], object_id: str | None = None
    ) -> FirstLinkCreate | None:
        check()
        with self.writer.db.transaction() as cursor:
            self.writer._check_owner(cursor)
            result = reviewable_create(cursor, self.writer, object_id)
            check()
            return result

    def has_rejected_create(self) -> bool:
        """Whether an exact refused local create is waiting to meet its accepted peer history."""
        with self._source() as check:
            candidate = self._reservation(check)
            return candidate is not None and candidate.refused

    async def _verify_reservation(
        self,
        client: TLDWAPIClient,
        check: Callable[[], None],
        candidate: FirstLinkCreate,
        history: list[SyncV2Envelope],
        max_pages: int,
    ) -> None:
        if any(
            candidate.matches_attempt(event, self.writer.device_id) for event in history
        ):
            raise NotesRemoteHistoryError("note_create_refusal_unconfirmed")
        if not candidate.refused:
            # Absence of a prepared request is durable proof no local send
            # occurred; require the head to originate in an independent history.
            if history[0].device_id == self.writer.device_id:
                raise NotesRemoteHistoryError("note_create_refusal_unconfirmed")
            return
        # The push response correlates the request and object; this catalog
        # distinguishes the refused preflight from an accepted projection blocker.
        page_size = 20
        for page_number in range(max_pages):
            try:
                with self._pinned_client(client, check) as current:
                    records = await current.list_sync_v2_conflicts(
                        dataset_id=self.owner.dataset_id,
                        device_id=self.writer.device_id,
                        domain="notes.note",
                        status="unresolved",
                        limit=page_size,
                        offset=page_number * page_size,
                    )
            except ValidationError:
                raise NotesRemoteHistoryError(
                    "note_create_refusal_unconfirmed"
                ) from None
            if len(records) > page_size or any(
                r.dataset_id != self.owner.dataset_id
                or r.domain != "notes.note"
                or r.status != "unresolved"
                for r in records
            ):
                break
            for record in records:
                if record.local_envelope_id != candidate.envelope_id:
                    continue
                if (
                    record.entity_id != candidate.object_id
                    or not record.conflict_id
                    or not record.server_sequence
                ):
                    raise NotesRemoteHistoryError("note_create_refusal_unconfirmed")
                # A matching-content independent create can fail the store's
                # compare-and-set after the adapter preflight has passed.
                for event in history:
                    if (
                        event.device_id == self.writer.device_id
                        or event.server_cursor >= record.server_sequence
                    ):
                        continue
                    if record.conflict_type == "stale_base_state" or (
                        record.conflict_type == "encrypted_content_edit"
                        and record.metadata.get("conflicting_envelope_id")
                        == event.client_envelope_id
                    ):
                        return
                raise NotesRemoteHistoryError("note_create_refusal_unconfirmed")
            if len(records) < page_size:
                break
        raise NotesRemoteHistoryError("note_create_refusal_unconfirmed")

    @contextmanager
    def _pinned_client(
        self, pinned: TLDWAPIClient, check: Callable[[], None]
    ) -> Iterator[TLDWAPIClient]:
        check()
        with self.writer.provider.sync_client_for_principal(
            *self.owner.scope[:2]
        ) as client:
            if pinned is not client:
                raise PermissionError("notes_source_changed")
            try:
                yield client
            except (TLDWAPIError, TimeoutError):
                raise NotesRemoteHistoryError("notes_history_unavailable") from None
        check()

    async def _pull(
        self, client: TLDWAPIClient, check: Callable[[], None], cursor: int, limit: int
    ) -> SyncV2PullResponse:
        try:
            with self._pinned_client(client, check) as current:
                page = await current.pull_sync_v2_envelopes(
                    dataset_id=self.owner.dataset_id,
                    device_id=self.writer.device_id,
                    domains=["notes.note"],
                    cursor=str(cursor),
                    page_size=limit,
                    include_own_changes=True,
                )
        except ValidationError:
            raise NotesRemoteHistoryError("invalid_notes_history_page") from None
        if (
            not isinstance(page, SyncV2PullResponse)
            or page.from_cursor not in (None, cursor)
            or len(page.envelopes) > limit
            or not isinstance(page.next_cursor, str)
            or not 1 <= len(page.next_cursor) <= 19
            or not page.next_cursor.isascii()
            or not page.next_cursor.isdecimal()
        ):
            raise NotesRemoteHistoryError("invalid_notes_history_page")
        try:
            validate_pulled_response_scope(
                dataset_id=self.owner.dataset_id,
                response_dataset_id=page.dataset_id,
                envelopes=page.envelopes,
                domains=("notes.note",),
            )
        except ValueError:
            raise NotesRemoteHistoryError("invalid_notes_history_page") from None
        continuation = int(page.next_cursor)
        if not cursor <= continuation <= _MAX_CURSOR or (
            page.has_more and continuation == cursor
        ):
            raise NotesRemoteHistoryError("invalid_notes_history_page")
        last = cursor
        for event in page.envelopes:
            if (
                event.adapter_version != 1
                or type(event.server_cursor) is not int
                or not last < event.server_cursor <= continuation
                or event.server_sequence not in (None, event.server_cursor)
                or event.status != "accepted"
                or not self._trusted_origin(event)
            ):
                raise NotesRemoteHistoryError("invalid_notes_history_page")
            last = event.server_cursor
        return page

    async def _frontier(self, client: TLDWAPIClient, check: Callable[[], None]) -> int:
        try:
            with self._pinned_client(client, check) as current:
                page = await current.get_sync_v2_notes_first_link_inventory(
                    dataset_id=self.owner.dataset_id,
                    device_id=self.writer.device_id,
                    offset=0,
                    limit=1,
                )
        except ValidationError:
            raise NotesRemoteHistoryError("invalid_notes_frontier") from None
        if not isinstance(page, SyncV2NotesFirstLinkInventoryPage) or (
            page.dataset_id,
            page.device_id,
        ) != (self.owner.dataset_id, self.writer.device_id):
            raise NotesRemoteHistoryError("invalid_notes_frontier")
        return page.through_server_cursor

    async def _verify_product(
        self, client: TLDWAPIClient, check: Callable[[], None], tip: SyncV2Envelope
    ) -> None:
        """A retained ledger event alone cannot prove this live Note is still present."""
        if tip.deleted:
            raise NotesRemoteHistoryError("remote_note_trashed")
        payload = normalize_pulled_notes_payload(tip.payload)
        if payload is None:
            raise NotesRemoteHistoryError("invalid_notes_payload")
        object_id = tip.object_id
        # The ordinary API's note ID is one path segment.
        if object_id in {".", ".."} or "/" in object_id or "\\" in object_id:
            raise NotesRemoteHistoryError("remote_note_product_unavailable")
        with self._pinned_client(client, check) as current:
            try:
                row = await current.get_server_note(quote(object_id, safe=""))
            except APIResponseError as exc:
                if exc.status_code != 404:
                    raise
                raise NotesRemoteHistoryError(
                    "remote_note_product_unavailable"
                ) from None
        if (
            not isinstance(row, dict)
            or row.get("id") != object_id
            or row.get("deleted") is not False
            or type(row.get("version")) is not int
            or row["version"] != tip.object_revision
            or any(
                row.get(key) != payload.get(key)
                for key in ("title", "content", "conversation_id", "message_id")
            )
        ):
            raise NotesRemoteHistoryError("remote_note_product_unavailable")

    async def apply_page(
        self, *, cursor: int, frontier: int, limit: int = 50
    ) -> RemoteNotesPage:
        """Apply only the eligible prefix; a lost checkpoint safely replays owner receipts."""
        _bounds(cursor, frontier, limit)
        writer = self.writer
        with self._source() as check:
            with writer.provider.sync_client_for_principal(
                *self.owner.scope[:2]
            ) as client:
                if cursor == frontier:
                    return RemoteNotesPage(cursor, "complete")
                try:
                    page = await self._pull(client, check, cursor, limit)
                except NotesRemoteHistoryError as exc:
                    return RemoteNotesPage(cursor, "held", str(exc))

            # The credential pin's exit above checks its captured source revision
            # before any product write. Check local authority inside each commit.
            def authorize(db_cursor: sqlite3.Cursor) -> None:
                with writer.provider.sync_client_for_principal(
                    *self.owner.scope[:2]
                ) as current:
                    if current is not client:
                        raise PermissionError("notes_source_changed")
                    check()
                    writer._check_owner(db_cursor)

            for event in page.envelopes:
                if event.server_cursor > frontier:
                    break
                outcome = self.owner.apply_note_envelope(event, authorize=authorize)
                if outcome["status"] not in {"applied", "noop"}:
                    return RemoteNotesPage(
                        cursor, "held", outcome["conflict_type"], event.object_id
                    )
                cursor = event.server_cursor
            return _progress(page, cursor, frontier)

    async def _verified_history(
        self,
        object_id: str,
        frontier: int,
        limit: int,
        max_pages: int,
        check: Callable[[], None],
    ) -> tuple[list[SyncV2Envelope], FirstLinkCreate | None]:
        _bounds(0, frontier, limit)
        if not isinstance(object_id, str) or not object_id.strip() or not frontier:
            raise ValueError("invalid_notes_review_subject")
        if type(max_pages) is not int or not 1 <= max_pages <= 1000:
            raise ValueError("invalid_notes_history_bounds")
        history = []
        candidate = self._reservation(check, object_id)
        cursor = 0
        with self.writer.provider.sync_client_for_principal(
            *self.owner.scope[:2]
        ) as client:
            current = await self._frontier(client, check)
            if current < frontier:
                raise NotesRemoteHistoryError("notes_history_frontier_regressed")
            for _ in range(max_pages):
                page = await self._pull(client, check, cursor, limit)
                for event in page.envelopes:
                    if event.server_cursor > current:
                        break
                    if event.apply_status != "applied":
                        raise NotesRemoteHistoryError("note_server_apply_unconfirmed")
                    if event.object_id == object_id:
                        if event.server_cursor > frontier:
                            raise NotesRemoteReviewStale("remote_note_head_changed")
                        history.append(event)
                    cursor = event.server_cursor
                progress = _progress(page, cursor, current)
                if progress.status == "held":
                    raise NotesRemoteHistoryError("notes_history_blocked")
                if progress.status == "complete":
                    break
                cursor = progress.cursor
            else:
                raise NotesRemoteHistoryError("notes_history_page_limit")
            if not history:
                raise NotesRemoteHistoryError("notes_review_subject_unavailable")
            if candidate is not None:
                await self._verify_reservation(
                    client, check, candidate, history, max_pages
                )
            await self._verify_product(client, check, history[-1])
            if current != await self._frontier(client, check):
                raise NotesRemoteHistoryError("notes_history_changed_during_review")
        return history, candidate

    def _review(
        self,
        history: list[SyncV2Envelope],
        frontier: int,
        check: Callable[[], None],
        reservation: FirstLinkCreate | None,
    ) -> NotesCollisionReview:
        fingerprint = self.owner._receipt_fingerprint(history[-1])

        def allowed(tip: SyncV2Envelope, through: int) -> bool:
            check()
            return (
                through == frontier
                and self.owner._receipt_fingerprint(tip) == fingerprint
            )

        return NotesCollisionReview(
            self.writer,
            review_allowed=allowed,
            owner=self.owner,
            reservation=reservation,
        )

    async def review_collision(
        self, *, object_id: str, frontier: int, limit: int = 50, max_pages: int = 100
    ) -> dict[str, Any]:
        """Return the two exact versions and available choices for explicit user review."""
        with self._source() as check:
            history, reservation = await self._verified_history(
                object_id, frontier, limit, max_pages, check
            )
            try:
                return self._review(history, frontier, check, reservation).open(
                    history, frontier=frontier
                )
            except ValueError as exc:
                if str(exc) == "note_source_unverified":
                    raise NotesRemoteHistoryError("note_source_unverified") from None
                raise NotesRemoteHistoryError(
                    "note_collision_review_unavailable"
                ) from None

    async def confirm_collision(
        self,
        *,
        object_id: str,
        frontier: int,
        review_id: str,
        choice: Literal["adopt", "keep_both"],
        limit: int = 50,
        max_pages: int = 100,
    ) -> dict[str, str]:
        """Re-read the authoritative history before committing this particular user's choice."""
        with self._source() as check:
            history, reservation = await self._verified_history(
                object_id, frontier, limit, max_pages, check
            )
            return self._review(history, frontier, check, reservation).confirm(
                review_id, history, choice=choice, frontier=frontier
            )
