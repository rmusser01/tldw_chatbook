"""Confirmation and content-free results for Settings' Reading List action."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager

from rich.markup import escape

from ...Sync_Interop.reading_control import ReadingUnavailable
from ...Widgets.confirmation_dialog import ConfirmationDialog


@contextmanager
def _worker_connections(screen):
    from ..Screens.settings_screen import _workspace_worker_connection
    from ...DB.Library_Collections_DB import LibraryCollectionsDB

    repo = getattr(screen.app_instance, "collections_capture_repository", None)
    db = getattr(repo, "db", None)
    owns_connection = (
        isinstance(db, LibraryCollectionsDB)
        and not db.is_memory_db
        and getattr(db._thread_local, "conn", None) is None
    )
    with _workspace_worker_connection(screen):
        try:
            yield
        finally:
            if owns_connection:
                db.close()


def _capture(screen):
    with _worker_connections(screen):
        return screen.app_instance.reading_bookmark_sync.capture()


def _run(screen, action):
    with _worker_connections(screen):
        return asyncio.run(screen.app_instance.reading_bookmark_sync.perform(action))


async def open_reading_dialog(screen):
    """Take the account and library snapshot before showing the confirmation."""
    try:
        if getattr(screen.app_instance, "collections_capture_repository", None) is None:
            screen.app_instance.ensure_collections_capture_services()
        action = await asyncio.to_thread(_capture, screen)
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
    enable = action.selected is None
    label = "Enable Reading List bookmarks" if enable else "Sync Reading List bookmarks"
    home = escape(action.server)
    message = (
        f"Link this local Reading List to your personal library on {home}? "
        "Manual sync will share URLs, titles, summaries, bookmark notes, status, favorites, tags and dates. "
        "Transfer starts when you next choose Sync Reading List bookmarks."
        if enable
        else f"Exchange bookmarks with {home} now? Both libraries can receive new bookmarks and edits."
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


async def run_reading_action(screen, action):
    try:
        message = await asyncio.to_thread(_run, screen, action)
    except ReadingUnavailable as exc:
        screen.app.notify(str(exc), severity="warning")
    except Exception:
        screen.app.notify(
            "Reading List sync stopped. Check the home connection and enrollment, then retry.",
            severity="warning",
        )
    else:
        screen.app.notify(message, timeout=12)
