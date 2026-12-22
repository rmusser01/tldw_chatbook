"""Persistence + navigation for Library review sets (task-28240).

The impure seam over the pure model in ``review_set_state``: it owns the
``review_sets`` / ``review_set_items`` tables (schema v4 of
``Library_Collections_DB``) and upholds the "one active set" invariant
transactionally (deactivate-then-activate), with the schema's partial UNIQUE
index as the backstop. Tombstone-aware navigation is delegated to the pure
functions; the caller injects an ``is_live`` predicate (a resolve against the
Media DB) so this layer never imports the Media DB.

See backlog/docs/design-library-review-sets.md.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, Iterable, Iterator, Mapping, Sequence
from uuid import uuid4

from tldw_chatbook.DB.Library_Collections_DB import LibraryCollectionsDB
from tldw_chatbook.Library.review_set_state import (
    IsLive,
    ReviewSet,
    ReviewSetItem,
    advance_cursor,
    is_complete,
    reconcile_pinned_items,
)


def _utc_now() -> str:
    """Return an ISO-8601 UTC timestamp (``...Z``), matching the sibling DBs."""
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


#: The provenance tags a review set may carry (task-28241 review: validated).
VALID_ORIGINS = frozenset({"browse", "selection", "read_later"})
_LIST_LIMIT_DEFAULT = 200
_LIST_LIMIT_MAX = 1000


@dataclass(frozen=True)
class _ResumePlan:
    """One reconciled resume, before (or instead of) its write."""

    review_set: ReviewSet
    items: tuple[ReviewSetItem, ...]
    cursor: int
    truncated: bool
    clear_completion: bool

    @property
    def unchanged(self) -> bool:
        """Nothing to write: same items, same cursor, already active."""
        return (
            self.items == self.review_set.items
            and self.cursor == self.review_set.cursor
            and self.review_set.active
            and not self.clear_completion
        )


class ReviewSetService:
    """CRUD + cursor persistence for review sets."""

    def __init__(
        self,
        db: LibraryCollectionsDB,
        *,
        id_factory: Callable[[], str] | None = None,
        now: Callable[[], str] | None = None,
    ) -> None:
        """Wire the service to a collections DB.

        Args:
            db: The ``LibraryCollectionsDB`` owning the v4 review-set tables.
            id_factory: Injectable set-id generator (tests pin it); defaults to
                a uuid-based factory.
            now: Injectable clock returning an ISO timestamp (tests pin it).
        """
        self._db = db
        self._id_factory = id_factory or (lambda: f"reviewset-{uuid4().hex}")
        self._now = now or _utc_now
        self._revision = 0

    @property
    def revision(self) -> int:
        """Count of committed writes through this service (task-31956).

        A cache-invalidation stamp for readers that would otherwise re-load
        a whole set to answer a question the last load already answered --
        the Media list's reviewed decoration is the first. Bumped by
        :meth:`_write`, which every mutating method opens its transaction
        through, so a new writer cannot forget to invalidate. One exception:
        :meth:`_resume` re-plans inside its own write transaction and bumps
        the counter itself, only when that re-plan actually writes.

        ponytail: per-INSTANCE, so it counts this service's own writes. The
        screen builds exactly one service over the collections DB (
        ``LibraryScreen._review_set_service``); a second writer against the
        same file would need a stamp read from the DB instead.

        A racing ``+= 1`` losing a count is harmless: every bump happens
        after its own commit, so a reader that stamped an older value still
        mismatches and re-reads. What a reader must NOT do is stamp a
        revision read AFTER its own load -- that claims a write it never
        saw (fix round 1).

        Returns:
            int: the number of writes committed through this instance so
            far; equal values mean nothing has changed since the last read.
        """
        return self._revision

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        """Open a write transaction and bump :attr:`revision` on commit."""
        with self._db.transaction() as conn:
            yield conn
        self._revision += 1

    # -- creation -------------------------------------------------------------

    def create_review_set(
        self,
        name: str,
        origin: str,
        items: Iterable[tuple[int, str]],
    ) -> str:
        """Pin an ordered snapshot and make it the active set.

        Items are ``(backing_media_id, title_snapshot)`` pairs in review order;
        duplicates by backing id are dropped keeping the first occurrence, and
        positions are assigned densely from 0. The previously active set (if
        any) is deactivated in the same transaction, upholding the single-active
        invariant. The new set opens at cursor 0.

        Args:
            name: Human label for the set. Must be non-empty after stripping.
            origin: Provenance tag; one of :data:`VALID_ORIGINS`.
            items: Ordered ``(backing_media_id, title_snapshot)`` pairs. Must
                contain at least one distinct item.

        Returns:
            The new set's id.

        Raises:
            ValueError: If ``origin`` is not an allowed tag, ``name`` is blank,
                or no distinct items are supplied (an empty set can neither be
                navigated nor completed, so it is never created or activated).
        """
        origin_tag = str(origin).strip()
        if origin_tag not in VALID_ORIGINS:
            raise ValueError(
                f"origin must be one of {sorted(VALID_ORIGINS)}, got {origin!r}"
            )
        label = str(name).strip()
        if not label:
            raise ValueError("a review set needs a non-empty name")

        pinned: list[tuple[int, str]] = []
        seen: set[int] = set()
        for backing_media_id, title in items:
            if backing_media_id in seen:
                continue
            seen.add(backing_media_id)
            pinned.append((int(backing_media_id), str(title)))
        if not pinned:
            raise ValueError("a review set needs at least one item")

        set_id = self._id_factory()
        timestamp = self._now()
        with self._write() as conn:
            self._deactivate_all(conn, timestamp)
            conn.execute(
                "INSERT INTO review_sets("
                "set_id, name, origin, cursor, active, completed_at, "
                "created_at, updated_at, deleted_at) "
                "VALUES(?, ?, ?, 0, 1, NULL, ?, ?, NULL)",
                (set_id, label, origin_tag, timestamp, timestamp),
            )
            conn.executemany(
                "INSERT INTO review_set_items("
                "set_id, position, backing_media_id, title_snapshot, done, done_at) "
                "VALUES(?, ?, ?, ?, 0, NULL)",
                [
                    (set_id, position, backing_media_id, title)
                    for position, (backing_media_id, title) in enumerate(pinned)
                ],
            )
        return set_id

    # -- reads ----------------------------------------------------------------

    def get_review_set(self, set_id: str) -> ReviewSet | None:
        """Return the (non-dismissed) set and its items, or ``None``.

        Args:
            set_id: The set to load.

        Returns:
            The :class:`ReviewSet`, or ``None`` when it is unknown or dismissed.
        """
        with self._db.read_transaction() as conn:
            return self._read_review_set(conn, set_id)

    def get_active_review_set(self) -> ReviewSet | None:
        """Return the one active set, or ``None`` when none is active.

        The active lookup and the set load share one read snapshot so they
        cannot disagree if state changes concurrently (task-28241 review).

        Returns:
            The active :class:`ReviewSet`, or ``None``.
        """
        with self._db.read_transaction() as conn:
            row = conn.execute(
                "SELECT set_id FROM review_sets "
                "WHERE active = 1 AND deleted_at IS NULL",
            ).fetchone()
            return (
                self._read_review_set(conn, row["set_id"])
                if row is not None
                else None
            )

    def list_review_sets(
        self, limit: int = _LIST_LIMIT_DEFAULT
    ) -> tuple[ReviewSet, ...]:
        """Return non-dismissed sets, newest activity first, bounded by ``limit``.

        Args:
            limit: Maximum sets to return; clamped to ``[1, 1000]`` so the
                result and its per-set loading cannot grow without bound.

        Returns:
            Up to ``limit`` :class:`ReviewSet` objects, ordered by most-recent
            activity.
        """
        bounded = max(1, min(int(limit), _LIST_LIMIT_MAX))
        with self._db.read_transaction() as conn:
            rows = conn.execute(
                "SELECT set_id FROM review_sets "
                "WHERE deleted_at IS NULL ORDER BY updated_at DESC, set_id "
                "LIMIT ?",
                (bounded,),
            ).fetchall()
            loaded = [
                self._read_review_set(conn, row["set_id"]) for row in rows
            ]
        return tuple(review_set for review_set in loaded if review_set is not None)

    # -- navigation + marks ---------------------------------------------------

    def advance(self, set_id: str, step: int, is_live: IsLive) -> int:
        """Move the cursor one live item forward/back, persist it, and return it.

        Tombstones are skipped (delegated to the pure model). A missing or
        dismissed set leaves nothing to move and returns 0.

        Args:
            set_id: The set to advance.
            step: ``+1`` for Next, ``-1`` for Prev.
            is_live: Media-DB liveness predicate.

        Returns:
            The new absolute cursor position.
        """
        timestamp = self._now()
        with self._write() as conn:
            review_set = self._read_review_set(conn, set_id)
            if review_set is None:
                return 0
            new_cursor = advance_cursor(
                review_set.items, review_set.cursor, step, is_live
            )
            conn.execute(
                "UPDATE review_sets SET cursor = ?, updated_at = ? "
                "WHERE set_id = ?",
                (int(new_cursor), timestamp, set_id),
            )
        return new_cursor

    def set_cursor(self, set_id: str, cursor: int) -> None:
        """Persist an absolute cursor position (used by picker jumps).

        Args:
            set_id: The set to reposition.
            cursor: The new absolute cursor position.
        """
        self._set_cursor(set_id, int(cursor))

    def mark_item_done(
        self, set_id: str, backing_media_id: int, done: bool
    ) -> None:
        """Set or clear an item's done mark by its backing media id.

        Args:
            set_id: The set that owns the item.
            backing_media_id: The item's backing media id.
            done: ``True`` to mark reviewed, ``False`` to clear the mark.
        """
        timestamp = self._now()
        with self._write() as conn:
            conn.execute(
                "UPDATE review_set_items SET done = ?, done_at = ? "
                "WHERE set_id = ? AND backing_media_id = ?",
                (1 if done else 0, timestamp if done else None,
                 set_id, int(backing_media_id)),
            )
            conn.execute(
                "UPDATE review_sets SET updated_at = ? WHERE set_id = ?",
                (timestamp, set_id),
            )

    def refresh_completion(self, set_id: str, is_live: IsLive) -> bool:
        """Recompute completion over live items and stamp/clear ``completed_at``.

        A set is complete only when it has at least one live item and every live
        item is done; an all-tombstoned set is never complete. Returns the
        current completion state.

        Args:
            set_id: The set to evaluate.
            is_live: Media-DB liveness predicate.

        Returns:
            ``True`` when the set is now complete.
        """
        timestamp = self._now()
        with self._write() as conn:
            # Read and write in ONE transaction so a concurrent mark cannot
            # commit between the completion check and the stamp (task-28241
            # review).
            review_set = self._read_review_set(conn, set_id)
            if review_set is None:
                return False
            complete = is_complete(review_set.items, is_live)
            if complete and review_set.completed_at is None:
                conn.execute(
                    "UPDATE review_sets SET completed_at = ?, updated_at = ? "
                    "WHERE set_id = ?",
                    (timestamp, timestamp, set_id),
                )
            elif not complete and review_set.completed_at is not None:
                conn.execute(
                    "UPDATE review_sets SET completed_at = NULL, updated_at = ? "
                    "WHERE set_id = ?",
                    (timestamp, set_id),
                )
        return complete

    # -- lifecycle ------------------------------------------------------------

    def activate(self, set_id: str) -> None:
        """Make ``set_id`` the single active set (deactivating any other).

        A missing or dismissed id is a no-op -- the current active set is left
        untouched rather than cleared (task-28241 review). The existence check
        and the activation share one transaction, so the previous active set is
        only deactivated once the new target is known to exist.

        Args:
            set_id: The set to activate.
        """
        timestamp = self._now()
        with self._write() as conn:
            exists = conn.execute(
                "SELECT 1 FROM review_sets "
                "WHERE set_id = ? AND deleted_at IS NULL",
                (set_id,),
            ).fetchone()
            if exists is None:
                return
            self._deactivate_all(conn, timestamp)
            conn.execute(
                "UPDATE review_sets SET active = 1, updated_at = ? "
                "WHERE set_id = ?",
                (timestamp, set_id),
            )

    def rolling_candidates(self, origin: str) -> tuple[ReviewSet, ...]:
        """Return the sets :meth:`resume_rolling_set` may resume, newest first.

        These are the newest non-dismissed set of ``origin`` and the newest
        unfinished one (one set when they coincide). A caller reads them to
        look up titles only for saved ids at least one of them does not pin
        yet: which one resumes is decided only after its catch-up
        (TASK-34000.36 fix rounds 4-5, R3 and X1).

        Args:
            origin: Provenance tag (``'read_later'``).

        Returns:
            Zero to two sets.
        """
        with self._db.read_transaction() as conn:
            ids = self._rolling_candidate_ids(conn, str(origin))
            loaded = [self._read_review_set(conn, set_id) for set_id in ids]
        return tuple(review_set for review_set in loaded if review_set is not None)

    def resume_rolling_set(
        self,
        origin: str,
        saved_ids: Sequence[int],
        titles: Mapping[int, str],
        *,
        cap: int,
    ) -> tuple[ReviewSet | None, bool]:
        """Resume ``origin``'s one rolling set, caught up with a store.

        TASK-34000.36 fix rounds 2-4 (rulings 2 and R2). Every set is caught up
        before anything is decided:
        - if the newest set is finished and catching up leaves it an
          unreviewed item (new saves), it becomes unfinished and resumes at
          its first new item;
        - otherwise the newest unfinished set, active or paused, resumes;
        - otherwise ``None``, and the caller builds one.

        Args:
            origin: Provenance tag to resume (``'read_later'``).
            saved_ids: Every id in the store, newest first.
            titles: Titles for the ids that may be appended.
            cap: The most items the set holds; only appended items are capped.

        Returns:
            ``(set, truncated)``; the set is ``None`` when nothing was resumed.
        """

        def plan(conn: sqlite3.Connection) -> _ResumePlan | None:
            ids = self._rolling_candidate_ids(conn, str(origin))
            for set_id in ids:
                candidate = self._plan_resume(conn, set_id, saved_ids, titles, cap, False)
                if candidate is None:
                    continue
                finished = candidate.review_set.completed_at is not None
                if not finished or not all(item.done for item in candidate.items):
                    return candidate
            return None

        return self._resume(plan)

    def resume_set(
        self,
        set_id: str,
        saved_ids: Sequence[int],
        titles: Mapping[int, str],
        *,
        cap: int,
        reopen: bool = False,
    ) -> tuple[ReviewSet | None, bool]:
        """Catch ``set_id`` up with a membership store and make it active.

        TASK-34000.36 fix rounds 2-4:
        - reconcile its items and cursor (:func:`reconcile_pinned_items`);
        - clear ``completed_at`` when ``reopen`` is set or an item is left
          unreviewed;
        - make it the one active set.

        All of this happens in one write transaction, which is skipped (no
        write, no :attr:`revision` bump) when nothing would change. Nothing is
        written when the set is missing or dismissed, or when nothing of it
        would remain (an empty store).

        Args:
            set_id: The set to resume.
            saved_ids: Every id in the store, newest first.
            titles: Titles for the ids that may be appended.
            cap: The most items the set holds; only appended items are capped.
            reopen: Clear the completion stamp, as picking a set does.

        Returns:
            ``(set, truncated)``; the set is ``None`` when nothing was resumed.
        """
        return self._resume(
            lambda conn: self._plan_resume(conn, set_id, saved_ids, titles, cap, reopen)
        )

    def _resume(
        self, plan: Callable[[sqlite3.Connection], _ResumePlan | None]
    ) -> tuple[ReviewSet | None, bool]:
        """Plan in a read; write only a plan that changes something (R3).

        The plan is redone under the write lock, so a concurrent writer
        between the two transactions is never overwritten with a stale plan.
        That second plan may find nothing left to write; then :attr:`revision`
        stays put, so the lock is taken without :meth:`_write`'s bump.
        """
        with self._db.read_transaction() as conn:
            planned = plan(conn)
        if planned is None:
            return None, False
        if planned.unchanged:
            return planned.review_set, planned.truncated
        with self._db.transaction() as conn:
            planned = plan(conn)
            if planned is None:
                return None, False
            if planned.unchanged:
                return self._read_review_set(conn, planned.review_set.set_id), planned.truncated
            self._apply_resume(conn, planned)
            resumed = self._read_review_set(conn, planned.review_set.set_id)
        self._revision += 1
        return resumed, planned.truncated

    def _plan_resume(
        self,
        conn: sqlite3.Connection,
        set_id: str,
        saved_ids: Sequence[int],
        titles: Mapping[int, str],
        cap: int,
        reopen: bool,
    ) -> _ResumePlan | None:
        review_set = self._read_review_set(conn, set_id)
        if review_set is None:
            return None
        items, cursor, truncated = reconcile_pinned_items(
            review_set.items, review_set.cursor, saved_ids, titles, cap=cap
        )
        if not items:
            return None
        clear_completion = review_set.completed_at is not None and (
            reopen or not all(item.done for item in items)
        )
        return _ResumePlan(review_set, items, cursor, truncated, clear_completion)

    def _apply_resume(self, conn: sqlite3.Connection, plan: _ResumePlan) -> None:
        set_id = plan.review_set.set_id
        timestamp = self._now()
        conn.execute("DELETE FROM review_set_items WHERE set_id = ?", (set_id,))
        conn.executemany(
            "INSERT INTO review_set_items("
            "set_id, position, backing_media_id, title_snapshot, done, done_at) "
            "VALUES(?, ?, ?, ?, ?, ?)",
            [
                (set_id, item.position, item.backing_media_id,
                 item.title_snapshot, 1 if item.done else 0, item.done_at)
                for item in plan.items
            ],
        )
        if plan.clear_completion:
            conn.execute(
                "UPDATE review_sets SET completed_at = NULL WHERE set_id = ?", (set_id,)
            )
        self._deactivate_all(conn, timestamp)
        conn.execute(
            "UPDATE review_sets SET cursor = ?, active = 1, updated_at = ? "
            "WHERE set_id = ?",
            (int(plan.cursor), timestamp, set_id),
        )

    @staticmethod
    def _rolling_candidate_ids(conn: sqlite3.Connection, origin: str) -> list[str]:
        """The newest set of ``origin``, then the newest unfinished one."""
        newest = conn.execute(
            "SELECT set_id FROM review_sets WHERE origin = ? AND deleted_at IS NULL "
            "ORDER BY created_at DESC, rowid DESC LIMIT 1",
            (origin,),
        ).fetchone()
        unfinished = conn.execute(
            "SELECT set_id FROM review_sets WHERE origin = ? AND deleted_at IS NULL "
            "AND completed_at IS NULL ORDER BY created_at DESC, rowid DESC LIMIT 1",
            (origin,),
        ).fetchone()
        ids: list[str] = []
        for row in (newest, unfinished):
            if row is not None and row["set_id"] not in ids:
                ids.append(row["set_id"])
        return ids

    def reopen(self, set_id: str) -> None:
        """Clear a set's completion stamp, keeping its done marks.

        Args:
            set_id: The completed set to reopen.
        """
        timestamp = self._now()
        with self._write() as conn:
            conn.execute(
                "UPDATE review_sets SET completed_at = NULL, updated_at = ? "
                "WHERE set_id = ?",
                (timestamp, set_id),
            )

    def dismiss(self, set_id: str) -> None:
        """Soft-delete a set and deactivate it.

        Args:
            set_id: The set to dismiss.
        """
        timestamp = self._now()
        with self._write() as conn:
            conn.execute(
                "UPDATE review_sets SET deleted_at = ?, active = 0, updated_at = ? "
                "WHERE set_id = ?",
                (timestamp, timestamp, set_id),
            )

    def undismiss(self, set_id: str, *, reactivate: bool) -> None:
        """Restore a dismissed set (the task-31236 undo receipt).

        Dismiss only flipped ``deleted_at``/``active``, so this is an
        un-tombstone: cursor and done marks come back untouched.
        Re-activation happens only when asked AND no other live set became
        active since -- the one-active invariant outranks the undo.

        Args:
            set_id: The dismissed set to restore.
            reactivate: Whether the set was active when dismissed.
        """
        timestamp = self._now()
        with self._write() as conn:
            conn.execute(
                "UPDATE review_sets SET deleted_at = NULL, updated_at = ? "
                "WHERE set_id = ?",
                (timestamp, set_id),
            )
            if reactivate:
                other_active = conn.execute(
                    "SELECT 1 FROM review_sets "
                    "WHERE active = 1 AND deleted_at IS NULL "
                    "AND set_id != ? LIMIT 1",
                    (set_id,),
                ).fetchone()
                if other_active is None:
                    conn.execute(
                        "UPDATE review_sets SET active = 1, updated_at = ? "
                        "WHERE set_id = ?",
                        (timestamp, set_id),
                    )

    def deactivate_set(self, set_id: str) -> None:
        """Deactivate ``set_id`` only if it is still the active set.

        TASK-34000.36 final nits (N1): retiring a stale set must not reach a
        set that became active since (a "Review these" build in between).

        Args:
            set_id: The set to deactivate.
        """
        with self._write() as conn:
            conn.execute(
                "UPDATE review_sets SET active = 0, updated_at = ? "
                "WHERE set_id = ? AND active = 1",
                (self._now(), set_id),
            )

    def deactivate_active(self) -> None:
        """Deactivate the active set ("Exit review"), keeping it resumable.

        task-28241: distinct from ``dismiss`` -- the set is not deleted, it just
        stops being the one the Reader walks; a later ``activate`` resumes it at
        its saved cursor. A no-op when nothing is active.
        """
        with self._write() as conn:
            self._deactivate_all(conn, self._now())

    # -- internals ------------------------------------------------------------

    def _read_review_set(
        self, conn: sqlite3.Connection, set_id: str
    ) -> ReviewSet | None:
        """Load a set and its items on a given connection (no own transaction).

        Shared by every read and by the atomic read-then-write paths, so a
        set's header and its items always come from one snapshot/transaction.
        """
        row = conn.execute(
            "SELECT * FROM review_sets WHERE set_id = ? AND deleted_at IS NULL",
            (set_id,),
        ).fetchone()
        if row is None:
            return None
        item_rows = conn.execute(
            "SELECT * FROM review_set_items WHERE set_id = ? ORDER BY position",
            (set_id,),
        ).fetchall()
        return self._to_review_set(row, item_rows)

    def _deactivate_all(self, conn: sqlite3.Connection, timestamp: str) -> None:
        conn.execute(
            "UPDATE review_sets SET active = 0, updated_at = ? "
            "WHERE active = 1 AND deleted_at IS NULL",
            (timestamp,),
        )

    def _set_cursor(self, set_id: str, cursor: int) -> None:
        timestamp = self._now()
        with self._write() as conn:
            conn.execute(
                "UPDATE review_sets SET cursor = ?, updated_at = ? "
                "WHERE set_id = ?",
                (int(cursor), timestamp, set_id),
            )

    @staticmethod
    def _to_review_set(
        row: sqlite3.Row, item_rows: Sequence[sqlite3.Row]
    ) -> ReviewSet:
        items = tuple(
            ReviewSetItem(
                position=int(item["position"]),
                backing_media_id=int(item["backing_media_id"]),
                title_snapshot=str(item["title_snapshot"]),
                done=bool(item["done"]),
                done_at=item["done_at"],
            )
            for item in item_rows
        )
        return ReviewSet(
            set_id=str(row["set_id"]),
            name=str(row["name"]),
            origin=str(row["origin"]),
            cursor=int(row["cursor"]),
            active=bool(row["active"]),
            completed_at=row["completed_at"],
            items=items,
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )
