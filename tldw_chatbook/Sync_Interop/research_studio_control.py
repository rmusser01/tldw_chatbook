"""Bind Studio consent to the selected owned workspace library."""

from dataclasses import dataclass, replace

from . import workspace_contract
from .personal_collection_control import LibraryProductAction, _selection_key
from .reading_control import ReadingAction, ReadingUnavailable
from .research_studio_contract import FEATURE
from .research_studio_files import FEATURE as FILES_FEATURE


@dataclass(frozen=True, repr=False, kw_only=True)
class ResearchStudioAction(LibraryProductAction):
    workspace: ReadingAction
    base: ReadingAction | None = None

    def require_current(self, control) -> None:
        """All Studio selections share a WorkspaceDB, account and profile revision.

        Recheck them together from one fresh profile read at each transfer boundary.
        """
        current, metadata = control._capture_profile(self.enrollment.feature)
        if current != self.enrollment:
            raise ReadingUnavailable("Studio enrollment changed. Reopen Settings.")
        for parent in (self.workspace, self.base):
            if parent is not None and parent != replace(
                current, feature=parent.feature, selected=metadata.get(parent.feature)
            ):
                raise ReadingUnavailable("Studio enrollment changed. Reopen Settings.")


def capture_studio(
    control, *, review: bool, files: bool = False
) -> ResearchStudioAction:
    """Capture both enrollments before displaying the Settings dialog."""
    parent = control.capture(feature=workspace_contract.FEATURE)
    if not parent.selected:
        raise ReadingUnavailable(
            "Enable and sync owned workspaces before syncing Studio artifacts."
        )
    base = control.capture(feature=FEATURE)
    if files and not base.selected:
        raise ReadingUnavailable(
            "Enable Research Studio artifacts before including files."
        )
    if base.selected and (files or control.capture(feature=FILES_FEATURE).selected):
        action = control._library_action(FILES_FEATURE, "Research Studio files", review)
        return ResearchStudioAction(
            action.enrollment, review, workspace=parent, base=base
        )
    if review and not base.selected:
        raise ReadingUnavailable(
            "Enable Research Studio artifacts and sync before reviewing changes."
        )
    return ResearchStudioAction(base, review, workspace=parent)


def studio_owner(control, action: ResearchStudioAction, selection: dict, check):
    """Keep the parent pinned throughout exchange under the shared WorkspaceDB lock."""
    from ..Workspaces.research_studio_sync import ResearchStudioSync

    parent = action.workspace
    if parent.selected != selection:
        raise ReadingUnavailable("Owned workspaces and Studio must use the same home.")

    if action.base is not None and action.base.selected != selection:
        raise ReadingUnavailable("Studio enrollment changed. Reopen Settings.")

    check()
    return ResearchStudioSync(
        control.app.workspace_registry_service,
        control.home_binding(parent, selection),
        _selection_key(selection, FEATURE),
        check,
        files_key=_selection_key(selection, FILES_FEATURE)
        if action.base is not None
        else None,
        workspace_key=_selection_key(selection, workspace_contract.FEATURE),
    ), check
