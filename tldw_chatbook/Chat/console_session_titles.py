"""Distinct auto-titles for chats started with the same text (TASK-47868)."""

from __future__ import annotations

from itertools import count
from typing import Any

from loguru import logger

from tldw_chatbook.Chat.console_chat_models import (
    CONSOLE_AUTO_TITLE_MAX_LENGTH,
    derive_console_session_title,
)


def distinct_console_session_title(store: Any, draft: str) -> str:
    """Derive a first-message title no open or saved chat already uses.

    A repeat gets the first free " (N)", its body shortened so the title stays
    within ``CONSOLE_AUTO_TITLE_MAX_LENGTH``.

    Args:
        store: The Console store (``sessions()``; ``persistence.db`` if saved
            chats are available).
        draft: The first message's validated text.

    Returns:
        The title, or "" for a blank draft.
    """
    title = derive_console_session_title(draft)
    if not title:
        return ""
    taken = {session.title.casefold() for session in store.sessions()}
    db = getattr(getattr(store, "persistence", None), "db", None)
    # Drop the cut-off last word so "(N)" variants, shorter bodies, still match.
    words = title.removesuffix("...").split()
    if db is not None:
        try:
            rows = db.search_conversations_by_title(
                " ".join(words[:-1] or words), limit=100
            )
            taken.update(str(row.get("title") or "").casefold() for row in rows)
        except Exception as error:  # noqa: BLE001 -- open tabs still count
            logger.debug(
                "Saved chat titles unavailable for auto-title: exception_type={}",
                type(error).__name__,
            )
    for number in count(2):
        if title.casefold() not in taken:
            return title
        suffix = f" ({number})"
        body = derive_console_session_title(
            draft, max_length=CONSOLE_AUTO_TITLE_MAX_LENGTH - len(suffix)
        )
        title = body + suffix
    return title  # pragma: no cover -- count() never ends
