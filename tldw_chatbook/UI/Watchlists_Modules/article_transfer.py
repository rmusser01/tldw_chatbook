"""Explicit local transfers from an open article (ADR-402)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping

from ...Chat.chat_handoff_models import ChatHandoffPayload
from ...Constants import LIBRARY_NAV_CONTEXT_NOTE_ID, TAB_LIBRARY
from ...Subscriptions.html_text import readable_body_text, strip_control_characters
from ...Utils.timestamps import utc_now_iso
from ...Widgets.confirmation_dialog import ConfirmationDialog
from ..Navigation.main_navigation import NavigateToScreen
from .screen_diagnostics import logger

if TYPE_CHECKING:
    from ..Screens.watchlists_collections_screen import WatchlistsCollectionsScreen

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
        captured = utc_now_iso()
        body = (
            f"{title}\nSource: {source}\nItem: {label(item.get('id'))}\nCaptured: {captured}\n\n"
            + text[:EXCERPT_LIMIT]
            + ("\n[Excerpt only]" if truncated else "")
        )
        return cls(title, body, truncated)

    def review_text(self) -> str:
        """Say what would be copied, and that it is not the whole article."""
        size = f"Copy {len(self.body)} characters including provenance?"
        if self.truncated:
            size += " Excerpt only: the full article is not copied."
        return f"{size}\n{self.body[:300]}{'…' if len(self.body) > 300 else ''}"

    async def save(self, app: Any) -> str | None:
        """Create a new local note and return its exact identity when available."""
        # Indent every line as literal content in the Markdown note viewer.
        content = "\n".join("    " + line for line in self.body.splitlines())
        from ...Notes.local_note_writer import save_local_note

        return await save_local_note(
            app.notes_scope_service,
            getattr(app, "notes_user_id", None) or "default_user",
            title=self.title,
            content=content,
            keywords=["watchlists"],
        )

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


def start_article_transfer(
    screen: WatchlistsCollectionsScreen, item: dict[str, Any], save: bool
) -> None:
    """Start one review; a save in flight must finish before the next."""
    if screen._article_save_pending:
        screen.notify("Saving a Library note. Wait for the receipt.")
        return
    screen.run_worker(
        _review_article_transfer(screen, item, save),
        exclusive=True,
        group="wl-article-transfer",
    )


async def _review_article_transfer(
    screen: WatchlistsCollectionsScreen, item: dict[str, Any], save: bool
) -> None:
    """Preview an excerpt, then save or stage it only on explicit consent."""

    def reading() -> bool:
        return (
            screen.is_attached
            and screen.app.screen is screen
            and screen.active_section == "items"
            and screen.runtime_backend == "local"
        )

    try:
        excerpt = await asyncio.to_thread(ArticleExcerpt.capture, item)
    except ValueError:
        screen.notify(
            "No readable text to copy. Open the original article.", severity="warning"
        )
        return
    if not reading():
        return
    accepted = await screen.app.push_screen_wait(
        ConfirmationDialog(
            title="Save a new local Library note"
            if save
            else "Stage in Console without sending",
            message=excerpt.review_text(),
            confirm_label="Save note" if save else "Stage excerpt",
            cancel_label="Cancel",
        )
    )
    if not accepted or not screen.is_attached or screen.runtime_backend != "local":
        return
    try:
        if not save:
            excerpt.stage(screen.app_instance)
            return
        screen._article_save_pending = True
        try:
            note_id = await excerpt.save(screen.app_instance)
        finally:
            screen._article_save_pending = False
    except Exception as exc:
        # The destination owns its failures, so any of them can arrive here.
        # Type only: the message could quote the article.
        logger.warning(f"Watchlists transfer failed ({type(exc).__name__})")
        screen.notify(
            "Transfer failed. The article is unchanged. Check the destination before retrying.",
            severity="error",
        )
        return
    if not note_id:
        screen.notify(
            "Could not verify a saved note. Check Library before retrying.",
            severity="warning",
        )
        return

    def still_reading() -> bool:
        open_id = (screen._selected_content_item or {}).get("id")
        return reading() and open_id == item.get("id")

    def report_open(opened: bool) -> None:
        if not opened:
            screen.app_instance.notify(
                f"Saved note {note_id}. Open Library → Notes to find it. No second save needed.",
                severity="warning",
                markup=False,
            )

    if not still_reading():
        screen.app_instance.notify(
            f"Saved note {note_id} in Library → Notes.", markup=False
        )
        return
    request = NavigateToScreen(
        TAB_LIBRARY,
        {LIBRARY_NAV_CONTEXT_NOTE_ID: note_id},
        is_current=still_reading,
        on_completion=report_open,
    )
    if not screen.post_message(request):
        request.report_completion(False)
    else:
        screen.notify("Saved a copy in Library → Notes.")
