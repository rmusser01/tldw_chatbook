"""Distinct auto-titles for chats started with the same text (TASK-47868).

A repeat gets the first free " (N)", its body shortened so the title stays
within ``CONSOLE_AUTO_TITLE_MAX_LENGTH``. Taken means: an open chat's title,
the title a first send still in flight has reserved, or a saved chat's title
(archived ones too), compared exactly.
"""

from __future__ import annotations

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
_SAVED_TITLES_SQL = "SELECT title FROM conversations WHERE deleted = 0 AND title IN ({})"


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


def _open_and_reserved_titles(store: Any) -> set[str]:
    """Open chats' titles and the titles their in-flight first sends staged."""
    taken = set()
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


def distinct_console_session_title(store: Any, draft: str) -> str:
    """Derive a first-message title no open, in-flight or saved chat uses.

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
    for start in count(1, _BATCH):
        candidates = _candidates(draft, start)
        if db is not None:
            try:
                rows = db.execute_query(
                    _SAVED_TITLES_SQL.format(", ".join("?" * len(candidates))),
                    tuple(candidates),
                    redact_params=True,  # The first message's words.
                ).fetchall()
                taken.update(row[0] for row in rows)
            except Exception as error:  # noqa: BLE001 -- open tabs still count
                logger.debug(
                    "Saved chat titles unavailable for auto-title: exception_type={}",
                    type(error).__name__,
                )
                db = None
        free = next((title for title in candidates if title not in taken), None)
        if free is not None:
            return free
    return ""  # pragma: no cover -- count() never ends
