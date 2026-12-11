"""Settings form for atomic name and description edits on named workspaces."""

from __future__ import annotations

from typing import TYPE_CHECKING

from textual.app import ComposeResult
from textual.css.query import QueryError
from textual.widgets import Button, Input, Static, TextArea

from tldw_chatbook.Workspaces.models import WorkspaceRecord
from tldw_chatbook.Workspaces.registry_service import WorkspaceRegistryServiceError

if TYPE_CHECKING:
    from ..Screens.settings_screen import SettingsScreen


class _SettingsWorkspaceDescription(TextArea):
    """Keep the rendered metadata baseline with the form that owns the edit."""

    def __init__(self, workspace: WorkspaceRecord) -> None:
        super().__init__(
            workspace.description,
            id="settings-workspace-description",
            classes="form-textarea",
        )
        self.original_workspace = workspace


def render_workspace_metadata(record: WorkspaceRecord) -> ComposeResult:
    """Render the editable fields and retain the values shown to this editor."""
    yield Static("Workspace name", classes="settings-detail-row")
    yield Input(
        value=record.name,
        id="settings-workspace-rename-input",
        classes="settings-compact-input",
    )
    yield Static("Description (optional)", classes="settings-detail-row")
    yield _SettingsWorkspaceDescription(record)
    yield Button("Save details", id="settings-workspace-rename-apply", compact=True)


def save_workspace_metadata(screen: SettingsScreen, event: Button.Pressed) -> None:
    event.stop()
    workspace_id = screen._settings_selected_workspace_id
    card = event.button.parent
    if not workspace_id or card is None:
        return
    registry = getattr(screen.app_instance, "workspace_registry_service", None)
    if registry is None:
        return
    try:
        name = card.query_one("#settings-workspace-rename-input", Input).value.strip()
        editor = card.query_one(_SettingsWorkspaceDescription)
    except QueryError:
        return
    shown = editor.original_workspace
    if shown.workspace_id != workspace_id:
        return
    description = editor.text.strip()
    try:
        registry.update_workspace_metadata(
            workspace_id,
            name=name if name != shown.name else None,
            description=description if description != shown.description else None,
            expected=shown,
        )
    except WorkspaceRegistryServiceError as exc:
        screen._set_settings_workspaces_result(
            str(exc), control_id="settings-workspace-rename-apply"
        )
        return
    screen._set_settings_workspaces_result(
        "Workspace renamed."
        if name != shown.name and description == shown.description
        else "Workspace details saved.",
        control_id="settings-workspace-rename-apply",
    )
    screen._refresh_settings_workspaces_pane()
