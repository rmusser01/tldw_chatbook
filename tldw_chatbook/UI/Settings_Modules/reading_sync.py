"""Confirmation and content-free results for Settings' Reading List action."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager, ExitStack
import json

from rich.markup import escape

from ...Sync_Interop.reading_control import ReadingUnavailable
from ...Widgets.confirmation_dialog import ConfirmationDialog


@contextmanager
def _worker_connections(screen, *, content=False):
    from ..Screens.settings_screen import _workspace_worker_connection
    from ...DB.Library_Collections_DB import LibraryCollectionsDB

    repo = getattr(screen.app_instance, "collections_capture_repository", None)
    db = getattr(repo, "db", None)
    owns_connection = (
        isinstance(db, LibraryCollectionsDB)
        and not db.is_memory_db
        and getattr(db._thread_local, "conn", None) is None
    )
    with ExitStack() as stack:
        stack.enter_context(_workspace_worker_connection(screen))
        if owns_connection:
            stack.callback(db.close)
        if content:
            from ...DB.ChaChaNotes_DB import CharactersRAGDB
            from ...DB.Client_Media_DB_v2 import MediaDatabase

            for name, cls in (
                ("chachanotes_db", CharactersRAGDB),
                ("media_db", MediaDatabase),
            ):
                target = getattr(screen.app_instance, name, None)
                if (
                    isinstance(target, cls)
                    and not target.is_memory_db
                    and getattr(target._local, "conn", None) is None
                ):
                    stack.callback(target.close_connection)
        yield


def _capture(screen, purpose="bookmarks"):
    with _worker_connections(screen):
        control = screen.app_instance.reading_bookmark_sync
        return (
            control.capture()
            if purpose == "bookmarks"
            else control.capture_content(review=purpose == "review")
        )


def _run(screen, action, decision=None):
    from ...Sync_Interop.reading_control import ReadingContentAction

    with _worker_connections(screen, content=isinstance(action, ReadingContentAction)):
        control = screen.app_instance.reading_bookmark_sync
        return asyncio.run(
            control.perform(action)
            if decision is None
            else control.perform(action, decision=decision)
        )


async def open_reading_dialog(screen, purpose="bookmarks"):
    """Take the account and library snapshot before showing the confirmation."""
    try:
        if getattr(screen.app_instance, "collections_capture_repository", None) is None:
            screen.app_instance.ensure_collections_capture_services()
        action = await asyncio.to_thread(_capture, screen, purpose)
        if purpose == "review":
            rows = await asyncio.to_thread(_run, screen, action)
            if screen.is_mounted:
                await _review_dialog(screen, action, rows)
            return
    except ReadingUnavailable as exc:
        screen.app.notify(str(exc), severity="warning")
        return
    except Exception:
        screen.app.notify(
            "Reading List sync could not open the local library or enrollment.",
            severity="warning",
        )
        return
    if not screen.is_mounted:
        return
    content = purpose == "content"
    enable = not action.selected if content else action.selected is None
    what = "Reading List content" if content else "Reading List bookmarks"
    label = f"Enable {what}" if enable else f"Sync {what}"
    home = escape(action.server)
    message = (
        f"Link this local Reading List to your personal library on {home}? "
        "Manual sync will share URLs, titles, summaries, bookmark notes, status, favorites, tags and dates. "
        "Transfer starts when you next choose Sync Reading List bookmarks."
        if enable
        else f"Exchange bookmarks with {home} now? Both libraries can receive new bookmarks and edits."
    )
    if content:
        if enable:
            message = (
                f"Share highlights and their annotations, linked Notes and Media references, saved searches, "
                f"and explicitly kept offline files with your personal library on {home}? "
                "Transfer starts the next time you choose Sync Reading List content."
            )
        else:
            message = (
                f"Exchange bookmarks, annotations, links, saved searches and kept files with {home} now? "
                "Independent edits will be available in Review Reading List changes."
            )

    async def confirm():
        screen._run_reading_bookmarks(action)

    screen.app.push_screen(
        ConfirmationDialog(
            title=label,
            message=message,
            confirm_label="Enable" if enable else "Sync",
            cancel_label="Cancel",
            confirm_callback=confirm,
        )
    )


async def _review_dialog(screen, action, rows):
    from ..Workflows_Modules.library import ChoiceModal

    if not rows:
        screen.app.notify("There are no Reading List changes to review.")
        return
    options = []
    for index, row in enumerate(rows):
        record = row.get("record") or {}
        label = (
            record.get("name")
            or record.get("title")
            or record.get("quote")
            or row["id"]
        )
        reason = row["reason"].replace("_", " ")
        options.append(
            (
                f"{record.get('kind', 'bookmark')} · {str(label)[:80]} · {reason}",
                str(index),
            )
        )
    picked = await screen.app.push_screen_wait(
        ChoiceModal("Review Reading List changes", tuple(options))
    )
    if picked is None:
        return
    row = rows[int(picked)]
    actionable = row.get("actionable", True)
    detail = "\n\n".join(
        heading + "\n" + json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2)
        for heading, value in (
            ("Chatbook", row.get("local")),
            ("Home", row.get("record")),
        )
    )
    choices = (
        (("Keep Chatbook version", "local"), ("Use home version", "home"))
        if actionable
        else (("Close", "close"),)
    )
    chosen = await screen.app.push_screen_wait(
        ChoiceModal(
            "Compare Reading List versions", choices, detail=detail, scroll_detail=True
        )
    )
    if chosen in ("local", "home"):
        screen._run_reading_bookmarks(action, (row, chosen))


async def run_reading_action(screen, action, decision=None):
    try:
        message = await asyncio.to_thread(_run, screen, action, decision)
    except ReadingUnavailable as exc:
        screen.app.notify(str(exc), severity="warning")
    except Exception:
        screen.app.notify(
            "Reading List sync stopped. Check the home connection and enrollment, then retry.",
            severity="warning",
        )
    else:
        screen.app.notify(message, timeout=12)
