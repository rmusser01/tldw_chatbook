"""Conversations Find-on-demand helpers (LIB-08).

TASK-34000.35 (L-31) carries these two functions byte-for-byte from PR
#4026, which creates this module with more helpers; when #4026 lands,
its version of this file replaces this one. Imported only inside
functions (ADR-097: never on the Library pre-import closure).
"""

from __future__ import annotations

from typing import Any


def conversation_find_available(screen: Any) -> bool:
    """Return True when the active Conversations reader can open Find (LIB-08)."""
    from tldw_chatbook.Widgets.Library.library_conversation_reader import (
        LibraryConversationReader,
    )

    readers = screen.query("#library-conversation-reader")
    return bool(readers) and readers.first(LibraryConversationReader).state.mode == "read"


def toggle_conversation_find(screen: Any) -> None:
    """Toggle the active Conversations reader's Find bar if mounted (LIB-08)."""
    from tldw_chatbook.Widgets.Library.library_conversation_reader import (
        LibraryConversationReader,
    )

    readers = screen.query("#library-conversation-reader")
    if readers:
        readers.first(LibraryConversationReader).toggle_find_bar()
