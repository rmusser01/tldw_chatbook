"""Shared confirmation and safety helpers for Library actions (LIB-12, LIB-13)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog

_EXPORT_LAST_FOLDER_ATTR = "_library_export_last_folder"


def resolve_export_dialog_location(screen: Any, current_destination: str = "") -> str:
    """Return the remembered session export folder, falling back to current parent or home."""
    from .library_file_export import library_export_picker_location

    if current_destination:
        parent = Path(current_destination).expanduser().parent
        if parent.is_dir():
            return str(parent)
    remembered = getattr(screen, _EXPORT_LAST_FOLDER_ATTR, "")
    if remembered:
        candidate = Path(str(remembered)).expanduser()
        if candidate.is_dir():
            return str(candidate)
    app = getattr(screen, "app", None)
    if app is not None:
        return library_export_picker_location(app)
    return str(Path.home())


def remember_export_dialog_folder(screen: Any, destination: Path | str) -> None:
    """Remember the parent folder of a chosen export destination for this session."""
    from .library_file_export import remember_export_directory

    dest_path = Path(destination).expanduser()
    parent = dest_path.parent
    if parent.is_dir():
        setattr(screen, _EXPORT_LAST_FOLDER_ATTR, str(parent))
    app = getattr(screen, "app", None)
    if app is not None:
        remember_export_directory(app, dest_path)


def confirm_export_overwrite_if_needed(
    screen: Any,
    destination: str,
    proceed: Callable[[], None],
) -> None:
    """Ask before overwriting an existing bulk `.zip` export file (LIB-12)."""
    from .library_file_export import export_destination_exists

    target = Path(destination).expanduser()
    try:
        exists = export_destination_exists(target)
    except OSError:
        proceed()
        return
    if not exists:
        proceed()
        return

    def _on_decision(confirmed: bool | None) -> None:
        if confirmed:
            proceed()

    screen.app.push_screen(
        ConfirmationDialog(
            title="Replace existing file?",
            message=f"{target.name} already exists in {target.parent}. Replace it?",
            confirm_label="Replace",
            cancel_label="Cancel",
            classes="destructive-confirm",
        ),
        callback=_on_decision,
    )


def format_artifact_action_error(key: Any, action_name: str) -> str:
    """Return human-readable failure copy matching the artifact kind and action (LIB-10)."""
    kind_noun = {
        "chatbook": "Chatbook",
        "dream": "Dream",
        "report": "report",
    }.get(getattr(key, "source", ""), "artifact")
    verb = {
        "keep": "keep",
        "unkeep": "remove from kept",
        "export": "export",
        "share": "share",
        "play": "play",
        "delete": "delete",
        "console": "open in Console",
        "source": "open source for",
    }.get(action_name, "update")
    return f"Could not {verb} this {kind_noun}. Please retry."


def confirm_highlight_delete(
    screen: Any,
    proceed: Callable[[], None],
) -> None:
    """Require explicit confirmation (Cancel focused) before deleting a highlight (LIB-13)."""

    def _on_decision(confirmed: bool | None) -> None:
        if confirmed:
            proceed()

    screen.app.push_screen(
        ConfirmationDialog(
            title="Delete highlight?",
            message="This permanently removes the selected highlight.",
            confirm_label="Delete",
            cancel_label="Cancel",
            classes="destructive-confirm",
        ),
        callback=_on_decision,
    )


def cancel_local_ingest_job_in_registry(
    registry: Any,
    payloads: Any,
    top_up_fn: Callable[[], None] | None,
    job_id: str,
) -> bool:
    """Cancel a local QUEUED or non-STT PARSING ingest job in ``registry`` (LIB-19)."""
    from tldw_chatbook.Library.library_ingest_state import IngestJobState

    if registry is None:
        return False
    job = registry.get_job(job_id)
    if (
        job is None
        or job.origin != "local"
        or job.state not in (IngestJobState.QUEUED, IngestJobState.PARSING)
    ):
        return False
    if registry.mark_cancelled(job_id, reason="Cancelled by user.") is None:
        return False
    if isinstance(payloads, dict):
        payloads.pop(job_id, None)
    if callable(top_up_fn):
        try:
            top_up_fn()
        except Exception:
            pass
    return True


COLLECTIONS_SORT_LABELS: dict[str, str] = {
    "saved_desc": "Newest saved",
    "saved_asc": "Oldest saved",
    "updated_desc": "Recently updated",
    "updated_asc": "Oldest updated",
    "title_asc": "Title A–Z",
    "title_desc": "Title Z–A",
    "relevance": "Best match",
}


_COLLECTIONS_ERROR_MESSAGES: dict[str, str] = {
    "availability_unknown": "Availability has not been checked yet.",
    "invalid_url": "Enter a valid http:// or https:// URL.",
    "invalid_filter_date": "Use YYYY-MM-DD format for filter dates.",
    "revision_conflict": "This capture changed since it was loaded. Refresh and retry.",
    "capture_save_failed": "Could not save this capture. Check the URL and retry.",
    "hard_delete_failed": "Could not permanently delete this capture. Please retry.",
    "legacy_recovery_failed": "Could not load legacy Collections recovery data.",
    "not_found": "This capture could not be found.",
    "note_not_found": "No note matches that ID.",
    "duplicate_note_link": "That note is already linked to this capture.",
    "empty_quote": "Enter a quote before saving a highlight.",
    "unsupported": "This action is not supported for the current Collections source.",
    "server_unavailable": "The Collections server is currently unavailable.",
    "timeout": "The Collections request timed out. Please retry.",
    "offline": "Cannot reach the Collections server while offline.",
    "read_only": "This Collections source is read-only.",
    "invalid_capture_identity": "The selected capture is no longer valid. Refresh the list.",
    "invalid_url_provenance": "The capture URL could not be verified.",
    "invalid_page_request": "The requested page or filter combination is invalid.",
}


def collections_sort_button_label(sort: str) -> str:
    """Return a human-readable Sort button label with cycle cue (LIB-21)."""
    from tldw_chatbook.Widgets.glyph_fallback import resolve_glyph

    human = COLLECTIONS_SORT_LABELS.get(sort, sort.replace("_", " ").capitalize())
    return f"Sort: {human} {resolve_glyph('⇄')}"


def humanize_collections_error(reason: str | None) -> str:
    """Map internal Collections snake_case error slugs to plain English (LIB-21)."""
    raw = (reason or "").strip()
    if not raw:
        return "Collections action failed."
    if raw in _COLLECTIONS_ERROR_MESSAGES:
        return _COLLECTIONS_ERROR_MESSAGES[raw]
    if " " in raw or raw.endswith("."):
        return raw
    words = raw.replace("_", " ").strip()
    return f"{words[:1].upper()}{words[1:]}."


def list_linkable_local_notes(app: Any, *, limit: int = 6) -> tuple[tuple[str, str], ...]:
    """Return up to ``limit`` recent local ``(note_id, title)`` pairs for quick linking."""
    try:
        notes_db = app.chachanotes_db
    except AttributeError:
        return ()
    if notes_db is None or not hasattr(notes_db, "list_notes"):
        return ()
    try:
        rows = notes_db.list_notes(limit=limit)
    except Exception:
        return ()
    result: list[tuple[str, str]] = []
    for row in rows or ():
        if isinstance(row, dict):
            note_id = str(row.get("id") or row.get("note_id") or "").strip()
            title = str(row.get("title") or "Untitled note").strip()
        else:
            note_id = str(getattr(row, "id", None) or getattr(row, "note_id", "") or "").strip()
            title = str(getattr(row, "title", None) or "Untitled note").strip()
        if note_id:
            result.append((note_id, title[:40]))
    return tuple(result)


def load_more_library_notes_trash(screen: Any) -> None:
    """Expand the Recently deleted notes page limit and refresh (LIB-24)."""
    from .screen_constants import LIBRARY_NOTES_TRASH_PAGE_SIZE

    current = int(
        getattr(screen, "_library_notes_trash_limit", LIBRARY_NOTES_TRASH_PAGE_SIZE)
        or LIBRARY_NOTES_TRASH_PAGE_SIZE
    )
    screen._library_notes_trash_limit = current + LIBRARY_NOTES_TRASH_PAGE_SIZE
    controller = getattr(screen, "_notes_controller", None)
    refresh = getattr(controller, "_refresh_library_notes_trash", None)
    if callable(refresh):
        refresh()


def sync_file_notes_delete_confirmation_ui(workspace: Any, relative_path: str) -> None:
    """Project File Notes delete confirmation into button, Cancel, copy, and toolbar (LIB-24)."""
    from textual.widgets import Button

    confirmed = bool(relative_path)
    workspace._delete_confirmation_path = relative_path
    delete = workspace.query_one("#file-notes-delete", Button)
    delete.label = "Confirm delete" if confirmed else "Delete"
    delete.set_class(confirmed, "-confirm-delete")
    delete.refresh(layout=True)
    for cancel in workspace.query("#file-notes-delete-cancel"):
        cancel.set_class(not confirmed, "hidden")
        cancel.disabled = not confirmed
        cancel.can_focus = confirmed
        cancel.display = confirmed
    for copy in workspace.query("#file-notes-delete-confirm-copy"):
        copy.update(
            f"Move “{relative_path}” to Recently deleted?" if confirmed else ""
        )
        copy.set_class(not confirmed, "hidden")
        copy.display = confirmed
    toolbar = delete.parent
    if toolbar is not None:
        toolbar.set_class(confirmed, "-confirm-delete")
        toolbar.refresh(layout=True)
    workspace._schedule_editor_action_layout()


def format_artifact_share_count(count: int) -> str:
    """Return properly pluralized 'Sharing N Chatbook(s)' phrase (LIB-29)."""
    return f"Sharing {count} {'Chatbook' if count == 1 else 'Chatbooks'}"


def render_artifact_share_strip(strip: Any, status: Any) -> None:
    """Update the Active Share strip status text and Copy URL visibility (LIB-29, LIB-30)."""
    from textual.widgets import Static

    strip.display = status is not None
    description = ""
    first_url = ""
    if status is not None:
        description = " · ".join(
            (format_artifact_share_count(status.artifact_count), *status.urls)
        )
        first_url = status.urls[0] if status.urls else ""
    strip._active_url = first_url
    for copy_btn in strip.query("#library-artifacts-share-copy-url"):
        copy_btn.display = bool(first_url)
    strip.query_one("#library-artifacts-share-status", Static).update(description)


def copy_artifact_share_strip_url(strip: Any) -> None:
    """Copy the active share URL from the strip to the clipboard (LIB-30)."""
    url = getattr(strip, "_active_url", "")
    if url:
        strip.app.copy_to_clipboard(url)
        strip.app.notify("Share URL copied.")
>>>>>>> 411ab1715e (fix(library): resolve all 10 P2/P3 UX audit findings (LIB-21..LIB-30, TASK-45400.21..30))
