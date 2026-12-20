"""Admit a workspace source exchange to its selected workspace and Media owners."""

from contextlib import contextmanager
from dataclasses import dataclass

from . import manual_media, workspace_contract
from .manual_product_source import _Blocked, _source
from .personal_collection_control import LibraryProductAction, _selection_key
from .reading_control import ReadingAction, ReadingUnavailable
from .research_source_contract import FEATURE


@dataclass(frozen=True, repr=False)
class ResearchSourceAction(LibraryProductAction):
    workspace: ReadingAction | None = None
    media_target: tuple | None = None


def capture_research_sources(control, *, review: bool) -> ResearchSourceAction:
    """Snapshot both prerequisites before the Settings confirmation opens."""
    workspace = control.capture(feature=workspace_contract.FEATURE)
    if not workspace.selected:
        raise ReadingUnavailable(
            "Enable and sync owned workspaces on this device first."
        )
    action = control._library_action(FEATURE, "Research workspace sources", review)
    try:
        media_db = control.app.media_db
    except AttributeError:
        media_db = None
    target = manual_media.preview(
        control.app.server_sync_service,
        media_db,
        workspace.scope,
    )
    if not target.get("media_enabled"):
        raise ReadingUnavailable(
            "Enable Media files for this library and sync them before syncing Research workspace sources."
        )
    return ResearchSourceAction(
        action.enrollment, review, workspace, target["media_target"]
    )


@contextmanager
def research_source_owner(control, action, selection, check):
    """Keep the admitted Media database and parent selection live through native commits."""
    from ..Workspaces.research_source_sync import ResearchSourceSync

    parent = action.workspace
    if parent is None or parent.selected != selection or not action.media_target:
        raise ReadingUnavailable(
            "The workspace library or Media enrollment changed. Reopen Settings."
        )
    app = control.app
    db = app.media_db
    try:
        with _source(
            app.server_sync_service,
            db,
            parent.scope,
            action.media_target,
            source_type=manual_media._MediaSource,
        ) as media:
            if not media.selection or (
                media.selection["dataset_id"],
                media.selection["server_owner_user_id"],
            ) != (selection["dataset"], selection["user"]):
                raise ReadingUnavailable(
                    "Media files and owned workspaces must use the same personal home."
                )

            def authorized():
                check()
                control._check(parent)
                media.check_transfer()

            authorized()
            yield (
                ResearchSourceSync(
                    app.workspace_registry_service,
                    control.home_binding(parent, selection),
                    _selection_key(selection, FEATURE),
                    authorized,
                    workspace_key=_selection_key(selection, workspace_contract.FEATURE),
                    media_db=db,
                    media_scope=manual_media.media_owner_scope(
                        parent.server, parent.principal, selection["dataset"]
                    ),
                ),
                authorized,
            )
    except _Blocked as exc:
        raise ReadingUnavailable(
            "The selected Media library changed. Reopen Settings and check Media sync."
        ) from exc
