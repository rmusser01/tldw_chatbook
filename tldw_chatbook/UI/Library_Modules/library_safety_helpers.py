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
    target = Path(destination).expanduser()
    if not target.exists():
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
            dangerous=True,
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
            dangerous=True,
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


def cancel_non_stt_local_ingest_job(app: Any, job_id: str) -> bool:
    """Cancel a local QUEUED or non-STT PARSING ingest job safely (LIB-19)."""
    try:
        cancel_fn = app.cancel_local_ingest_job
    except AttributeError:
        return False
    return bool(cancel_fn(job_id))
