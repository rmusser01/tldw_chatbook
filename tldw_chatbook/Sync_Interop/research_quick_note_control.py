"""Hold the selected Notes and workspace owners for a manual Quick Notes exchange."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

from . import manual_database_notes, workspace_contract
from .manual_product_source import _Blocked
from .personal_collection_control import LibraryProductAction, _selection_key
from .reading_control import ReadingAction, ReadingUnavailable
from .research_chat_control import (
    ResearchChatAction,
    capture_research_chat,
    research_chat_owner,
)
from .research_quick_note_contract import FEATURE
from .research_source_control import (
    ResearchSourceAction,
    capture_research_sources,
    research_source_owner,
)


@dataclass(frozen=True, repr=False)
class QuickNoteAction(LibraryProductAction):
    workspace: ReadingAction | None = None
    notes_target: tuple | None = None
    sources: ResearchSourceAction | None = None
    chat: ResearchChatAction | None = None


def capture_quick_notes(control, *, review: bool) -> QuickNoteAction:
    """Bind consent to this installation's workspace and canonical Notes selections."""
    parent = control.capture(feature=workspace_contract.FEATURE)
    if not parent.selected:
        raise ReadingUnavailable(
            "Enable and sync owned workspaces before syncing Quick Notes."
        )
    preview = manual_database_notes.preview(
        control.app.server_sync_service, control.app.chachanotes_db, parent.scope
    )
    if not preview["enabled"]:
        raise ReadingUnavailable(
            "Enable and sync database Notes with this home before syncing Quick Notes."
        )
    action = control._library_action(FEATURE, "Research Quick Notes", review)
    try:
        sources = capture_research_sources(control, review=True)
    except ReadingUnavailable:
        sources = None
    try:
        chat = capture_research_chat(control, review=True)
    except ReadingUnavailable:
        chat = None
    return QuickNoteAction(
        action.enrollment, review, parent, preview["target"], sources, chat
    )


@contextmanager
def quick_note_owner(control, action, selection, check):
    """Recheck the same database, account and optional provenance owner at commit."""
    from ..Workspaces.research_quick_note_sync import ResearchQuickNoteSync

    app = control.app
    parent = action.workspace
    if parent is None or parent.selected != selection or not action.notes_target:
        raise ReadingUnavailable(
            "The workspace or database Notes selection changed. Reopen Settings."
        )
    dataset = selection["dataset"]
    try:
        with ExitStack() as stack:
            notes = stack.enter_context(
                manual_database_notes._source(
                    app.server_sync_service,
                    app.chachanotes_db,
                    parent.scope,
                    action.notes_target,
                )
            )
            if (
                not notes.selection
                or notes.selection["dataset_id"] != dataset
                or notes.selection["purge_scope"]["owner_id"] != selection["user"]
            ):
                raise ReadingUnavailable(
                    "Database Notes and owned workspaces must use the same personal home."
                )
            notes.require_proof()
            notes.authorize_selection(dataset)
            source_owner = None
            if (
                action.sources is not None
                and action.sources.enrollment.selected == selection
            ):
                try:
                    source_owner, _ = stack.enter_context(
                        research_source_owner(control, action.sources, selection, check)
                    )
                except ReadingUnavailable:
                    pass  # Notes without source provenance can still travel.
            chat_owner = None
            if action.chat is not None and action.chat.enrollment.selected == selection:
                try:
                    chat_owner, _ = stack.enter_context(
                        research_chat_owner(control, action.chat, selection, check)
                    )
                except ReadingUnavailable:
                    pass  # Only message references require the Chat selection.

            def authorized():
                check()
                control._check(parent)
                notes.check()
                notes.require_server()

            authorized()
            yield (
                ResearchQuickNoteSync(
                    app.workspace_registry_service,
                    control.home_binding(parent, selection),
                    _selection_key(selection, FEATURE),
                    authorized,
                    workspace_key=_selection_key(selection, workspace_contract.FEATURE),
                    notes_scope=(parent.server, parent.principal, dataset),
                    notes_db=app.chachanotes_db,
                    source_owner=source_owner,
                    chat_owner=chat_owner,
                ),
                authorized,
            )
    except _Blocked as exc:
        raise ReadingUnavailable(
            "Database Notes enrollment changed. Reopen Settings and check Notes sync."
        ) from exc
