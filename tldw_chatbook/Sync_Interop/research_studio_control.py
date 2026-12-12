"""Bind Studio consent to the selected owned workspace library."""

from dataclasses import dataclass

from . import workspace_contract
from .personal_collection_control import LibraryProductAction, _selection_key
from .reading_control import ReadingAction, ReadingUnavailable
from .research_studio_contract import FEATURE


@dataclass(frozen=True, repr=False, kw_only=True)
class ResearchStudioAction(LibraryProductAction):
    workspace: ReadingAction


def capture_studio(control, *, review: bool) -> ResearchStudioAction:
    """Capture both enrollments before displaying the Settings dialog."""
    parent = control.capture(feature=workspace_contract.FEATURE)
    if not parent.selected:
        raise ReadingUnavailable(
            "Enable and sync owned workspaces before syncing Studio artifacts."
        )
    action = control._library_action(FEATURE, "Research Studio artifacts", review)
    return ResearchStudioAction(action.enrollment, review, workspace=parent)


def studio_owner(control, action: ResearchStudioAction, selection: dict, check):
    """Keep the parent pinned throughout exchange under the shared WorkspaceDB lock."""
    from ..Workspaces.research_studio_sync import ResearchStudioSync

    parent = action.workspace
    if parent.selected != selection:
        raise ReadingUnavailable("Owned workspaces and Studio must use the same home.")

    def authorized():
        check()
        control._check(parent)

    authorized()
    return ResearchStudioSync(
        control.app.workspace_registry_service,
        control.home_binding(parent, selection),
        _selection_key(selection, FEATURE),
        authorized,
        workspace_key=_selection_key(selection, workspace_contract.FEATURE),
    ), authorized
