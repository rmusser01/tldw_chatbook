"""Pure cursor/progress logic for Library review sets (task-28240).

A review set is a snapshot: an ordered list of pinned media items plus an
absolute cursor position. Items are never renumbered, so a deleted item leaves
a *tombstone* at its position. The one exception is a Read later set: each
time it is opened it catches up with the read-later store, and its positions
are renumbered (``reconcile_pinned_items``; TASK-34000.36, AC#7). Which items
are still live is decided by an
injected ``is_live`` predicate (a resolve against the Media DB, wired at a
higher layer) -- this module stays pure and DB-free so the navigation model is
unit-testable in isolation.

Everything the user sees -- progress, completion, the walk -- is computed over
LIVE items only; the cursor is an absolute position that survives deletions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Mapping

IsLive = Callable[[int], bool]
"""Predicate: does this backing media id still resolve to a live item?"""

REVIEW_SET_CAP = 500
"""Max distinct items a review set pins (task-28242). One source of truth for
the collect/build/notify/query paths so they cannot disagree."""


@dataclass(frozen=True)
class ReviewSetItem:
    """One pinned member of a review set.

    Attributes:
        position: Absolute 0-based order, pinned at creation and never
            changed -- except in a Read later set, which is renumbered densely
            each time it catches up with the store (``reconcile_pinned_items``).
        backing_media_id: The local ``Media(id)``; the canonical id is
            ``local:media:{backing_media_id}``.
        title_snapshot: Title captured at pin time. Load-bearing: it is the
            only title available once the item is deleted (there is no
            cross-database join, see the design doc).
        done: Whether the user has marked this item reviewed.
        done_at: ISO timestamp of the done mark, or ``None``.
    """

    position: int
    backing_media_id: int
    title_snapshot: str
    done: bool
    done_at: str | None = None


@dataclass(frozen=True)
class ReviewSet:
    """A whole review set as loaded from persistence.

    Attributes:
        set_id: Opaque unique id.
        name: Human label (e.g. a tag or "8 selected items").
        origin: Provenance -- ``'browse'`` | ``'selection'`` | ``'read_later'``.
        cursor: Absolute position of the current item.
        active: Whether this is the one set the Reader is currently walking.
        completed_at: ISO timestamp once every live item is done, else ``None``.
        items: The pinned members, in ascending position order.
        created_at: ISO creation timestamp.
        updated_at: ISO timestamp of the last mutation.
    """

    set_id: str
    name: str
    origin: str
    cursor: int
    active: bool
    completed_at: str | None
    items: tuple[ReviewSetItem, ...]
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class ReviewProgress:
    """The set's live progress, as shown in the Reader chrome.

    Attributes:
        index: 1-based ordinal of the cursor's item among LIVE items (0 when
            the set has no live items).
        total: Number of live items.
        reviewed: Number of live items marked done.
    """

    index: int
    total: int
    reviewed: int


def _live_items(
    items: tuple[ReviewSetItem, ...], is_live: IsLive
) -> list[ReviewSetItem]:
    """Return the live items in ascending position order.

    ``is_live`` is evaluated exactly once per item here; callers that need both
    the cursor resolved and the cursor advanced work off this single snapshot
    (via :func:`_resolve_within`) so a liveness value that changes mid-call can
    never desync the two.
    """
    return [
        item
        for item in sorted(items, key=lambda entry: entry.position)
        if is_live(item.backing_media_id)
    ]


def _resolve_within(live_positions: list[int], cursor: int) -> int:
    """Resolve ``cursor`` against an already-computed live-position snapshot.

    Pure and snapshot-local (no ``is_live`` re-evaluation): a live cursor is
    kept, a tombstoned cursor resolves to the next live position ahead, else
    the nearest live position behind; an empty snapshot returns ``cursor``.
    """
    if not live_positions:
        return cursor
    if cursor in live_positions:
        return cursor
    ahead = [position for position in live_positions if position > cursor]
    return ahead[0] if ahead else live_positions[-1]


def resolve_cursor(
    items: tuple[ReviewSetItem, ...], cursor: int, is_live: IsLive
) -> int:
    """Return the nearest live position for ``cursor``.

    A live cursor is returned unchanged. A cursor on a tombstone resolves
    forward to the next live position, or -- when nothing live is ahead --
    back to the nearest live position. An empty (all-tombstoned) set returns
    ``cursor`` unchanged, since there is nowhere live to land.

    Args:
        items: The set's pinned items.
        cursor: The current absolute position.
        is_live: Liveness predicate.

    Returns:
        A live position, or ``cursor`` when the set has no live items.
    """
    return _resolve_within(
        [item.position for item in _live_items(items, is_live)], cursor
    )


def advance_cursor(
    items: tuple[ReviewSetItem, ...], cursor: int, step: int, is_live: IsLive
) -> int:
    """Move the cursor one live item forward (``step=1``) or back (``step=-1``).

    Tombstones between the current and the next live item are skipped. The
    cursor clamps at the first and last live items (advancing past an end stays
    put). The starting cursor is resolved first, so advancing off a tombstone
    behaves like advancing from the nearest live item.

    The live snapshot is taken once and both the resolve and the step run
    against it, so ``current`` is always present in it -- a liveness value that
    flips mid-call cannot raise (task-28241 review).

    Args:
        items: The set's pinned items.
        cursor: The current absolute position.
        step: ``+1`` for Next, ``-1`` for Prev.
        is_live: Liveness predicate.

    Returns:
        The new absolute (live) position.
    """
    live_positions = [item.position for item in _live_items(items, is_live)]
    if not live_positions:
        return cursor
    current = _resolve_within(live_positions, cursor)
    current_index = live_positions.index(current)
    new_index = current_index + (1 if step > 0 else -1 if step < 0 else 0)
    new_index = max(0, min(new_index, len(live_positions) - 1))
    return live_positions[new_index]


def review_progress(
    items: tuple[ReviewSetItem, ...], cursor: int, is_live: IsLive
) -> ReviewProgress:
    """Compute the live progress readout for ``cursor``.

    The live snapshot is taken once and the cursor is resolved within it, so
    the ordinal and the totals always agree (task-28241 review).

    Args:
        items: The set's pinned items.
        cursor: The current absolute position.
        is_live: Liveness predicate.

    Returns:
        A :class:`ReviewProgress` over the live items.
    """
    live = _live_items(items, is_live)
    total = len(live)
    reviewed = sum(1 for item in live if item.done)
    if total == 0:
        return ReviewProgress(index=0, total=0, reviewed=0)
    positions = [item.position for item in live]
    resolved = _resolve_within(positions, cursor)
    index = positions.index(resolved) + 1 if resolved in positions else 1
    return ReviewProgress(index=index, total=total, reviewed=reviewed)


@dataclass(frozen=True)
class WalkOutcome:
    """The result of planning one Next/Prev step over a set.

    Attributes:
        new_cursor: The absolute cursor position after the step.
        mark_done_backing_id: The backing id to auto-mark done (the item being
            left on a forward step), or ``None`` (Prev never marks; a no-op step
            marks nothing except a forward press on the last item -- the
            completion gesture).
        target: The item to load at ``new_cursor``, or ``None`` when the step
            did not move (nothing new to open).
    """

    new_cursor: int
    mark_done_backing_id: int | None
    target: ReviewSetItem | None


def plan_walk(
    items: tuple[ReviewSetItem, ...], cursor: int, step: int, is_live: IsLive
) -> WalkOutcome:
    """Plan one Reader step over the set (pure; the screen applies the effects).

    Forward (``step > 0``) marks the current live item done -- "advancing marks
    the item you leave" -- including a forward press on the last item, which
    marks it done in place (the completion gesture). Prev (``step < 0``) never
    marks. Tombstones are skipped when choosing the target.

    Args:
        items: The set's pinned items.
        cursor: The current absolute position.
        step: ``+1`` for Next, ``-1`` for Prev.
        is_live: Liveness predicate.

    Returns:
        A :class:`WalkOutcome` describing the new cursor, any done mark, and the
        item to load (``None`` when the cursor did not move).
    """
    # One live snapshot for the whole plan, so the resolve, the step, and the
    # mark can never disagree if liveness flips mid-call (task-28241 review).
    live = _live_items(items, is_live)
    live_backing_ids = {item.backing_media_id for item in live}
    live_positions = [item.position for item in live]
    resolved = _resolve_within(live_positions, cursor)
    if live_positions:
        current_index = live_positions.index(resolved)
        step_delta = 1 if step > 0 else -1 if step < 0 else 0
        new_index = max(0, min(current_index + step_delta, len(live_positions) - 1))
        new_cursor = live_positions[new_index]
    else:
        new_cursor = cursor
    by_position = {item.position: item for item in items}
    resolved_item = by_position.get(resolved)
    mark_done_backing_id = (
        resolved_item.backing_media_id
        if step > 0
        and resolved_item is not None
        and resolved_item.backing_media_id in live_backing_ids
        else None
    )
    target = by_position.get(new_cursor) if new_cursor != resolved else None
    return WalkOutcome(
        new_cursor=new_cursor,
        mark_done_backing_id=mark_done_backing_id,
        target=target,
    )


def format_review_progress(progress: ReviewProgress) -> str:
    """Render the Reader's compact progress line.

    Args:
        progress: The live progress to render.

    Returns:
        ``"No items to review"`` for an empty set, ``"All N reviewed"`` once
        every live item is done, else ``"X of M · N reviewed"``.
    """
    if progress.total == 0:
        return "No items to review"
    if progress.reviewed >= progress.total:
        return f"All {progress.total} reviewed"
    return f"{progress.index} of {progress.total} · {progress.reviewed} reviewed"


def build_pinned_items(
    pairs: "Iterable[tuple[int, str]]", *, cap: int = REVIEW_SET_CAP
) -> tuple[list[tuple[int, str]], bool]:
    """Build the pinned ``(backing_media_id, title)`` list for a new set.

    task-28242: a set is a snapshot, so the entry points pin an ordered list at
    creation. Duplicates by backing id are dropped keeping the first
    occurrence, and the list is capped at ``cap`` items (a several-thousand-item
    "review set" is not a review set). Duplicates that follow the cap are *not*
    counted as truncation -- only distinct items actually dropped are.

    Args:
        pairs: Ordered ``(backing_media_id, title)`` pairs (order is preserved).
        cap: Maximum distinct items to pin.

    Returns:
        ``(items, truncated)`` -- the pinned pairs, and whether the cap dropped
        at least one distinct item.
    """
    seen: set[int] = set()
    items: list[tuple[int, str]] = []
    truncated = False
    for backing_media_id, title in pairs:
        bid = int(backing_media_id)
        if bid in seen:
            continue
        if len(items) >= cap:
            truncated = True
            break
        seen.add(bid)
        items.append((bid, str(title)))
    return items, truncated


def reconcile_pinned_items(
    items: "Iterable[ReviewSetItem]",
    cursor: int,
    saved_ids: "Iterable[int]",
    titles: "Mapping[int, str]",
    *,
    cap: int = REVIEW_SET_CAP,
) -> tuple[tuple[ReviewSetItem, ...], int, bool]:
    """Bring a resumed set's items in line with a membership store.

    TASK-34000.36 fix rounds 2-3 (AC#7): a Read later set is the one exception
    to the snapshot rule above. Home's count and the view it opens read the
    same store, so each time the set is opened it catches up with it:
    - items still in ``saved_ids`` keep their order and done marks, and are
      never dropped by the cap;
    - the others are dropped;
    - saved items not pinned yet are appended in ``saved_ids`` order, as long
      as they have a title and room remains under ``cap``.

    Positions are re-numbered densely from 0.

    Args:
        items: The set's pinned members, in position order.
        cursor: The set's absolute cursor position.
        saved_ids: Every id in the store, newest saved first (uncapped, so an
            older item that is still saved is never dropped).
        titles: Titles for the ids that may be appended; an id without one
            is not appended.
        cap: The most items the set holds; only appended items are capped.

    Returns:
        ``(items, cursor, truncated)``. ``truncated`` is True when the cap left
        saved items out. The cursor stays on its item. If that item was
        dropped, it moves to the next kept item after it, else to the first
        appended item, else to the last kept item. When every kept item is
        reviewed, it goes to the first appended item: a finished set that
        gains new saves resumes at them (fix round 4, ruling R2). Empty
        items give cursor 0.
    """
    saved = dict.fromkeys(int(backing_media_id) for backing_media_id in saved_ids)
    ordered = sorted(items, key=lambda item: item.position)
    kept = [item for item in ordered if item.backing_media_id in saved]
    pinned = {item.backing_media_id for item in ordered}
    candidates = [bid for bid in saved if bid not in pinned]
    added = [bid for bid in candidates if bid in titles][: max(cap - len(kept), 0)]
    new_cursor = next(
        (index for index, item in enumerate(kept) if item.position >= cursor),
        len(kept) if added else max(len(kept) - 1, 0),
    )
    if added and all(item.done for item in kept):
        new_cursor = len(kept)
    result = [
        ReviewSetItem(index, item.backing_media_id, item.title_snapshot, item.done, item.done_at)
        for index, item in enumerate(kept)
    ] + [
        ReviewSetItem(len(kept) + offset, bid, str(titles[bid]), False, None)
        for offset, bid in enumerate(added)
    ]
    truncated = len(added) < len(candidates) and len(result) >= cap
    return tuple(result), new_cursor, truncated


def build_picker_rows(
    sets: "Iterable[ReviewSet]", is_live: IsLive
) -> list[tuple[str, str, str, bool]]:
    """Build the set-picker's display rows (task-28243).

    Args:
        sets: Review sets in display order (the service lists newest-activity
            first).
        is_live: Liveness predicate covering every backing id in ``sets``.

    Returns:
        ``(set_id, name, detail_label, active)`` per set, where
        ``detail_label`` is :func:`format_review_progress` over the set's
        live items, suffixed with the created MINUTE ("YYYY-MM-DD HH:MM";
        task-31238: auto-names like "2 selected items" otherwise render
        identical rows for two selection sets — and Qodo on #2366: a
        date-only suffix left same-DAY twins identical too).
    """
    return [
        (
            review_set.set_id,
            review_set.name,
            _with_created_date(
                format_review_progress(
                    review_progress(
                        review_set.items, review_set.cursor, is_live
                    )
                ),
                review_set.created_at,
            ),
            review_set.active,
        )
        for review_set in sets
    ]


def _with_created_date(label: str, created_at: str) -> str:
    """Suffix ``label`` with ``created_at``'s "YYYY-MM-DD HH:MM", if valid."""
    stamp = (created_at or "")[:16]
    if (
        len(stamp) == 16
        and stamp[4] == "-"
        and stamp[7] == "-"
        and stamp[10] == "T"
        and stamp[13] == ":"
    ):
        return f"{label} · {stamp[:10]} {stamp[11:]}"
    return label


def is_empty(items: tuple[ReviewSetItem, ...], is_live: IsLive) -> bool:
    """True when the set has no live items (every pinned item is a tombstone).

    Args:
        items: The set's pinned items.
        is_live: Liveness predicate.

    Returns:
        ``True`` when every pinned item is a tombstone.
    """
    return not _live_items(items, is_live)


def is_complete(items: tuple[ReviewSetItem, ...], is_live: IsLive) -> bool:
    """True when the set has at least one live item and every live item is done.

    An empty (all-tombstoned) set is NOT complete -- it is empty (see
    :func:`is_empty`).

    Args:
        items: The set's pinned items.
        is_live: Liveness predicate.

    Returns:
        ``True`` when at least one item is live and all live items are done.
    """
    live = _live_items(items, is_live)
    return bool(live) and all(item.done for item in live)


# TASK-34000.36 L-34 (owner ruling, 2026-12-13): Media ▸ Sets ▸ "Review
# read-later (N)" is the one place items saved for later are found again.
# Read later's confirmation names it, and the Sets picker's action shows the
# same count, so the two read alike.

READ_LATER_ENTRY: str = "Review read-later"
"""The Sets picker's action that builds a set from the read-later queue."""

READ_LATER_EMPTY_REASON: str = (
    "Review read-later unavailable — nothing is saved for later. "
    "Press Read later on an open Media item."
)
"""Why the picker's read-later action is disabled when the queue is empty."""


def read_later_entry_label(count: int | None) -> str:
    """Return the picker action's label, with the queue count when known.

    Args:
        count: How many items are saved for later, or ``None`` when no
            counter could answer.

    Returns:
        ``"Review read-later"`` for ``None``, else ``"Review read-later (N)"``.
    """
    if count is None:
        return READ_LATER_ENTRY
    return f"{READ_LATER_ENTRY} ({count})"


def read_later_saved_notice(count: int | None) -> str:
    """Return Read later's confirmation, naming where the item can be found.

    Args:
        count: The read-later count after the save, or ``None`` to leave the
            number out.

    Returns:
        ``"Saved for later · find it in Media ▸ Sets ▸ "`` plus the picker
        action's label (:func:`read_later_entry_label`) and a full stop.
    """
    return (
        "Saved for later · find it in Media ▸ Sets ▸ "
        + read_later_entry_label(count)
        + "."
    )
