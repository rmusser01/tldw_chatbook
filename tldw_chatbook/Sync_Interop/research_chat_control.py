"""Bind Research Chat to both native libraries throughout a manual exchange."""

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from ..Backup_Recovery.activation import execution_scope
from . import workspace_contract
from .personal_collection_control import LibraryProductAction, _selection_key
from .reading_control import ReadingAction, ReadingUnavailable, _file_identity
from .research_chat_contract import FEATURE


@dataclass(frozen=True, repr=False)
class ResearchChatAction(LibraryProductAction):
    workspace: ReadingAction | None = None
    chat_identity: tuple | None = None


def capture_research_chat(control, *, review: bool) -> ResearchChatAction:
    """Require separate, explicit consent on the same personal enrollment."""
    parent = control.capture(feature=workspace_contract.FEATURE)
    if not parent.selected:
        raise ReadingUnavailable(
            "Enable and sync owned workspaces before syncing Research Chat."
        )
    db = getattr(control.app, "chachanotes_db", None)
    if db is None:
        raise ReadingUnavailable(
            "Open the local Chat library before syncing Research Chat."
        )
    action = control._library_action(FEATURE, "Research workspace Chat", review)
    return ResearchChatAction(
        action.enrollment, review, parent, tuple(_file_identity(db))
    )


@contextmanager
def research_chat_owner(control, action, selection, check):
    """Pin the native Chat file alongside the workspace registry in ReadingSyncControl."""
    from ..Workspaces.research_chat_sync import ResearchChatSync

    parent = action.workspace
    if parent is None or parent.selected != selection:
        raise ReadingUnavailable(
            "Owned workspaces and Research Chat must use the same home."
        )
    app = control.app
    db = app.chachanotes_db

    def authorized():
        check()
        control._check(parent)
        if (
            db is not app.chachanotes_db
            or tuple(_file_identity(db)) != action.chat_identity
        ):
            raise ReadingUnavailable("The Chat library changed. Reopen Settings.")

    with execution_scope(
        ("config", "runtime.sync_state", "db.chachanotes.primary"), Path(db.db_path)
    ) as allowed:
        if not allowed:
            raise ReadingUnavailable("Backup recovery has paused Research Chat sync.")
        authorized()
        yield (
            ResearchChatSync(
                app.workspace_registry_service,
                control.home_binding(parent, selection),
                _selection_key(selection, FEATURE),
                authorized,
                workspace_key=_selection_key(selection, workspace_contract.FEATURE),
                chat_db=db,
            ),
            authorized,
        )
