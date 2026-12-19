"""The toast for a Console turn that ended out of sight (TASK-47883).

"Return to Console" told a user already looking at Console to go where they
were: the turn had ended in another tab. With Console on screen the toast
names that tab instead. The runtime sends it with markup off, as a title is
user text.
"""

from __future__ import annotations

from typing import Any

from tldw_chatbook.Utils.character_display_text import (
    sanitize_character_display_label,
)

#: Room for a recognizable title in a toast; longer ones end in "…".
_TITLE_CHARACTERS = 40


def terminal_notice_copy(
    *, failed: bool, console_on_screen: bool, store: Any, conversation_id: str
) -> str:
    """Return the toast for a turn whose conversation is not the visible tab.

    Args:
        failed: Whether the turn failed (else it completed).
        console_on_screen: Whether Console shows (alone or under a modal).
        store: The Console chat store, for the open tabs and their titles.
        conversation_id: The persisted conversation the turn belongs to.
    """
    outcome = "failed" if failed else "completed"
    if not console_on_screen:
        return f"A Console turn {outcome} while hidden. Return to Console to review."
    try:
        title = next(
            (
                session.title
                for session in store.sessions()
                if getattr(session, "persisted_conversation_id", None)
                == conversation_id
            ),
            None,
        )
    except Exception:  # noqa: BLE001 -- an unreadable store names no tab
        title = None
    if title is None:
        return f"A Console turn {outcome} in another chat. Open it from the rail."
    title = sanitize_character_display_label(title, max_characters=500) or "Untitled"
    if len(title) > _TITLE_CHARACTERS:
        title = f"{title[: _TITLE_CHARACTERS - 1].rstrip()}…"
    return f'A Console turn {outcome} in the "{title}" tab. Switch to it to review.'
