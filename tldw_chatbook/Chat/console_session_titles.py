"""Distinct auto-titles for chats started with the same text (TASK-47868).

A repeat gets the first free " (N)", its body shortened so the title stays
within ``CONSOLE_AUTO_TITLE_MAX_LENGTH``. Taken means: an open chat's title,
the title a first send still in flight has reserved, any title picked in this
process, or a saved chat's title (archived ones too), compared exactly.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from itertools import count
from typing import Any

from loguru import logger

from tldw_chatbook.Chat.console_chat_models import (
    CONSOLE_AUTO_TITLE_MAX_LENGTH,
    derive_console_session_title,
)

#: Candidate titles looked up per saved-chat query; more repeats query again.
_BATCH = 100
#: Exact titles, no FTS ranking or result cap: deleted rows only are skipped.
#: No index (that is a schema bump): a full scan, so it never runs on the loop.
_SAVED_TITLES_SQL = (
    "SELECT DISTINCT title FROM conversations WHERE deleted = 0 AND title IN ({})"
)


@dataclass(frozen=True)
class TitleLookup:
    """Candidate titles in order, and the ones saved chats already use."""

    draft: str
    candidates: tuple[str, ...]
    saved: frozenset[str]


def _candidates(draft: str, start: int) -> list[str]:
    """Titles ``start`` .. ``start + _BATCH - 1``; 1 is the plain title."""
    titles = []
    for number in range(start, start + _BATCH):
        suffix = f" ({number})" if number > 1 else ""
        body = derive_console_session_title(
            draft, max_length=CONSOLE_AUTO_TITLE_MAX_LENGTH - len(suffix)
        )
        titles.append(body + suffix)
    return titles


def _picked_titles(store: Any) -> set[str]:
    """Every title this store's first sends picked. Never shrinks: a closed
    tab's commit can land after another send read the saved titles."""
    return vars(store).setdefault("_console_picked_titles", set())


def _open_and_reserved_titles(store: Any) -> set[str]:
    """Open chats' titles, the ones in-flight first sends staged, and every
    title picked in this process."""
    taken = set(_picked_titles(store))
    for session in store.sessions():
        taken.add(session.title)
        preparation = store.preparation_for_session(session.id)
        staged = (
            store.staged_durable_turn_identity_for(preparation.preparation_id)
            if preparation is not None
            else None
        )
        if staged is not None:
            taken.add(staged.title)
    return taken


def _saved_titles(db: Any, draft: str, taken: frozenset[str]) -> TitleLookup:
    """Blocking: batches of candidates until one is free of saved chats and
    of ``taken`` (the open, in-flight and picked titles)."""
    candidates: list[str] = []
    saved: set[str] = set()
    for start in count(1, _BATCH):
        batch = _candidates(draft, start)
        candidates += batch
        if db is not None:
            try:
                rows = db.execute_query(
                    _SAVED_TITLES_SQL.format(", ".join("?" * len(batch))),
                    tuple(batch),
                    redact_params=True,  # The first message's words.
                ).fetchall()
                saved.update(row[0] for row in rows)
            except Exception as error:  # noqa: BLE001 -- open tabs still count
                logger.debug(
                    "Saved chat titles unavailable for auto-title: exception_type={}",
                    type(error).__name__,
                )
                db = None
        if any(title not in saved and title not in taken for title in batch):
            return TitleLookup(draft, tuple(candidates), frozenset(saved))
    raise AssertionError("unreachable")  # pragma: no cover -- count() never ends


async def look_up_title(store: Any, draft: str) -> TitleLookup | None:
    """Read saved chats' titles for ``draft`` on a worker thread.

    Returns:
        The lookup for ``pick_title``; None for a blank draft, or when the
        lookup fails (the chat keeps its own title).
    """
    if not derive_console_session_title(draft):
        return None
    taken = frozenset(_open_and_reserved_titles(store))
    db = getattr(getattr(store, "persistence", None), "db", None)

    def read_and_close() -> TitleLookup:
        try:
            return _saved_titles(db, draft, taken)
        finally:  # the worker thread's connection would outlive the app
            retire = getattr(db, "retire_finite_worker_connection", None)
            if callable(retire):
                retire()

    try:
        return await asyncio.to_thread(read_and_close)
    except Exception as error:  # noqa: BLE001 -- e.g. the executor shut down
        logger.debug(
            "Auto-title lookup failed: exception_type={}", type(error).__name__
        )
        return None


def pick_title(store: Any, lookup: TitleLookup) -> str:
    """The first candidate no saved, open or in-flight chat uses.

    Synchronous, so a caller that stages the result in the same step leaves
    no gap for another first send to take it. Titles staged since the lookup
    count too, and the pick is remembered for later picks.
    """
    taken = lookup.saved | _open_and_reserved_titles(store)
    free = next((title for title in lookup.candidates if title not in taken), None)
    # ponytail: blocking redo if titles staged since took every candidate;
    # needs a batch of first sends of one text in flight at once.
    title = free if free is not None else distinct_console_session_title(store, lookup.draft)
    _picked_titles(store).add(title)
    return title


def distinct_console_session_title(store: Any, draft: str) -> str:
    """Derive a first-message title no open, in-flight or saved chat uses.

    Blocking: the Console reads saved titles with ``look_up_title`` and
    picks with ``pick_title`` instead.

    Args:
        store: The Console store (``sessions()`` and its staged first-send
            identities; ``persistence.db`` when saved chats are available).
        draft: The first message's validated text.

    Returns:
        The title, or "" for a blank draft.
    """
    if not derive_console_session_title(draft):
        return ""
    taken = _open_and_reserved_titles(store)
    db = getattr(getattr(store, "persistence", None), "db", None)
    lookup = _saved_titles(db, draft, frozenset(taken))
    taken |= lookup.saved
    return next(title for title in lookup.candidates if title not in taken)
