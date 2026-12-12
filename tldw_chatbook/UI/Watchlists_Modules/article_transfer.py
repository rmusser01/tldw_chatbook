"""Explicit local transfers from an open article (ADR-402)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping

from ...Chat.chat_handoff_models import ChatHandoffPayload
from ...Notes.notes_scope_service import ScopeType
from ...Subscriptions.html_text import readable_body_text, strip_control_characters

EXCERPT_LIMIT = 4000
TITLE_LIMIT = 120


@dataclass(frozen=True)
class ArticleExcerpt:
    """An immutable, bounded plain-text capture, independent of reader movement."""

    title: str
    body: str
    truncated: bool

    @classmethod
    def capture(cls, item: Mapping[str, Any]) -> ArticleExcerpt:
        """Capture a readable excerpt without copying credentials from source URLs."""

        def label(value: Any) -> str:
            return " ".join(strip_control_characters(str(value or "")).split())[
                :TITLE_LIMIT
            ]

        title = label(item.get("title")) or "Watchlists article"
        source = (
            label(item.get("source_name") or item.get("source_title")) or "Watchlists"
        )
        text = readable_body_text(
            item.get("content") or item.get("content_preview")
        ).strip()
        if not text:
            raise ValueError("No article body available")
        truncated = len(text) > EXCERPT_LIMIT or not item.get("content")
        captured = datetime.now(timezone.utc).isoformat(timespec="seconds")
        body = (
            f"{title}\nSource: {source}\nItem: {label(item.get('id'))}\nCaptured: {captured}\n\n"
            + text[:EXCERPT_LIMIT]
            + ("\n[Excerpt only]" if truncated else "")
        )
        return cls(title, body, truncated)

    async def save(self, app: Any) -> str | None:
        """Create a new local note and return its exact identity when available."""
        # Indent every line as literal content in the Markdown note viewer.
        content = "\n".join("    " + line for line in self.body.splitlines())
        service = app.notes_scope_service
        user_id = getattr(app, "notes_user_id", None) or "default_user"

        def save_local() -> str | None:
            from ...DB.base_db import operation_owned_connection

            local = service.local_notes_service
            previous = local._db_instances.get(user_id)
            database = local.notes_db(user_id)
            try:
                with (
                    operation_owned_connection(database),
                    local.bound_notes_db(user_id, database),
                ):
                    result = asyncio.run(
                        service.save_note(
                            scope=ScopeType.LOCAL_NOTE.value,
                            title=self.title,
                            content=content,
                            user_id=user_id,
                            keywords=["watchlists"],
                        )
                    )
                note_id = result.get("id") if isinstance(result, Mapping) else result
                return note_id if isinstance(note_id, str) and note_id else None
            finally:
                # First use opens a worker handle before entering the context.
                if previous is not database and not database.is_memory_db:
                    database.close()

        return await asyncio.to_thread(save_local)

    def stage(self, app: Any) -> None:
        """Prepare context for the user to review in Console without submitting."""
        app.open_chat_with_handoff(
            ChatHandoffPayload(
                source="watchlists_collections",
                item_type="watchlist-article",
                title=self.title,
                body=self.body,
                body_truncated=self.truncated,
                display_summary="Watchlists article excerpt staged for review.",
                suggested_prompt="Summarize this article and identify claims to verify.",
            )
        )
