"""One off-loop write of a new local note, shared by Console and Watchlists."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Mapping
from typing import Any


async def save_local_note(
    service: Any, user_id: str, *, title: str, content: str, keywords: list[str]
) -> str | None:
    """Save a note through local Notes authority on a finite worker.

    Args:
        service: The app's notes scope service.
        user_id: The identity the note is saved under.
        title: Note title.
        content: Full note text.
        keywords: Keywords to attach.

    Returns:
        The exact created note ID, or None when the Notes owner changed
        before the write or no usable ID came back.
    """
    local = service.local_notes_service
    template = getattr(local, "unified_db_template", None)
    expected_path = getattr(template, "db_path_str", None)
    expected_database = getattr(local, "_db_instances", {}).get(user_id)

    def save_local() -> Any:
        from ..DB.base_db import operation_owned_connection
        from .notes_scope_service import ScopeType

        # A first-use route opens its initial handle before the operation
        # context can observe it. Only that newly created route's worker
        # handle needs explicit retirement; borrowed handles stay borrowed.
        previous = getattr(local, "_db_instances", {}).get(user_id)
        database = local.notes_db(user_id)
        try:
            with (
                operation_owned_connection(database),
                local.bound_notes_db(user_id, database),
            ):
                if (
                    service.local_notes_service is not local
                    or getattr(local, "unified_db_template", None) is not template
                    or (
                        expected_path is not None
                        and getattr(database, "db_path_str", None) != expected_path
                    )
                    or (
                        expected_database is not None
                        and database is not expected_database
                    )
                ):
                    return None
                result = service.save_note(
                    scope=ScopeType.LOCAL_NOTE.value,
                    title=title,
                    content=content,
                    user_id=user_id,
                    keywords=keywords,
                )
                return asyncio.run(result) if inspect.isawaitable(result) else result
        finally:
            if previous is not database and not database.is_memory_db:
                database.close()

    result = await asyncio.to_thread(save_local)
    note_id = result.get("id") if isinstance(result, Mapping) else result
    return note_id if isinstance(note_id, str) and note_id else None
