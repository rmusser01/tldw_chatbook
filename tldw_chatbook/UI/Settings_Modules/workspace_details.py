"""Settings form for atomic name and description edits on named workspaces.

Also what keeps text typed on the workspace card and not saved yet
(TASK-73119): a rebuild of the same card puts it back, and opening another
card asks first.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from textual.app import ComposeResult
from textual.css.query import QueryError
from textual.widget import Widget
from textual.widgets import Button, Input, Static, TextArea

from tldw_chatbook.Workspaces.models import WorkspaceRecord
from tldw_chatbook.Workspaces.registry_service import WorkspaceRegistryServiceError

from ...state.settings_config_models import SettingsCategoryId
from ...Widgets.confirmation_dialog import ConfirmationDialog
from ...Widgets.Settings_Widgets.project_index_binding_card import (
    ProjectIndexBindingCard,
)
from .unsaved_state import PANES, note_saved, pane_dirty

if TYPE_CHECKING:
    from ..Screens.settings_screen import SettingsRegion, SettingsScreen

_CARD = "#settings-workspace-card"
_NAME = "settings-workspace-rename-input"
_DESCRIPTION = "settings-workspace-description"
#: On a card whose text the user chose to discard: its rebuild keeps nothing.
_DISCARDED = "-text-discarded"


class _SettingsWorkspaceDescription(TextArea):
    """Keep the rendered metadata baseline with the form that owns the edit."""

    def __init__(self, workspace: WorkspaceRecord) -> None:
        super().__init__(
            workspace.description,
            id=_DESCRIPTION,
            classes="form-textarea",
        )
        self.original_workspace = workspace


def render_workspace_metadata(record: WorkspaceRecord) -> ComposeResult:
    """Render the editable fields and retain the values shown to this editor."""
    yield Static("Workspace name", classes="settings-detail-row")
    yield Input(
        value=record.name,
        id=_NAME,
        classes="settings-compact-input",
    )
    yield Static("Description (optional)", classes="settings-detail-row")
    yield _SettingsWorkspaceDescription(record)
    yield Button("Save details", id="settings-workspace-rename-apply", compact=True)


def _edited(control: Widget, field_id: str, text: str, typed_over: str) -> str | None:
    """``text`` when the field holds an edit, else None.

    After a rebuild a kept field's stored value can differ from the one it was
    typed over, so typing that old value back is an edit too: Save has to send
    it, or it would report a save that never happened.
    """
    from ..Screens.settings_screen import SettingsRegion

    for node in control.ancestors:
        if isinstance(node, SettingsRegion):
            opened = node.saved_values.get(field_id)
            if isinstance(opened, str) and text != opened.strip():
                return text
    return text if text != typed_over else None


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
        name = card.query_one(f"#{_NAME}", Input).value.strip()
        editor = card.query_one(_SettingsWorkspaceDescription)
    except QueryError:
        return
    shown = editor.original_workspace
    if shown.workspace_id != workspace_id:
        return
    description = editor.text.strip()
    new_name = _edited(event.button, _NAME, name, shown.name)
    new_description = _edited(
        event.button, _DESCRIPTION, description, shown.description
    )
    try:
        editor.original_workspace = registry.update_workspace_metadata(
            workspace_id,
            name=new_name,
            description=new_description,
            expected=shown,
        )
    except WorkspaceRegistryServiceError as exc:
        screen._set_settings_workspaces_result(
            str(exc), control_id="settings-workspace-rename-apply"
        )
        return
    screen._set_settings_workspaces_result(
        "Workspace renamed."
        if new_name is not None and new_description is None
        else "Workspace details saved.",
        control_id="settings-workspace-rename-apply",
    )
    note_saved(screen, _NAME, name)
    note_saved(screen, _DESCRIPTION, description)
    screen._refresh_settings_workspaces_pane()


@dataclass
class _UnsavedText:
    """What a workspace card's fields held beyond the values they opened with."""

    workspace_id: str
    record: WorkspaceRecord | None
    #: By control id: the text and its cursor.
    fields: dict[str, tuple[str, Any]] = field(default_factory=dict)
    #: By folder binding: ``ProjectIndexBindingCard.take_choices``.
    index_choices: dict[str, tuple[tuple, tuple]] = field(default_factory=dict)


def _text(control: Input | TextArea) -> str:
    return control.text if isinstance(control, TextArea) else control.value


def _card(region: Widget) -> Widget | None:
    return next(iter(region.query(_CARD)), None)


def take_unsaved_text(region: SettingsRegion) -> _UnsavedText | None:
    """Read the workspace card's unsaved text before a rebuild removes it.

    Args:
        region: The Settings pane about to be rebuilt.

    Returns:
        The text for ``put_back_unsaved_text``; None without a card, or when
        the user chose to discard it.
    """
    card = _card(region)
    if card is None or not card.name or card.has_class(_DISCARDED):
        return None
    editor = next(iter(card.query(_SettingsWorkspaceDescription)), None)
    kept = _UnsavedText(card.name, editor.original_workspace if editor else None)
    for control in card.query("Input, TextArea").results((Input, TextArea)):
        opened = region.saved_values.get(control.id or "")
        if isinstance(opened, str) and _text(control).strip() != opened.strip():
            kept.fields[control.id] = (_text(control), control.selection)
    for index in card.query(ProjectIndexBindingCard):
        with suppress(QueryError):  # not composed yet: nothing typed
            kept.index_choices[index.binding_id] = index.take_choices()
    return kept


def put_back_unsaved_text(region: SettingsRegion, kept: _UnsavedText | None) -> None:
    """Show ``kept`` again on the rebuilt card, if it is the same workspace's.

    A field nobody typed in shows the registry's current value. A typed name or
    description keeps the value it was typed over, so Save still refuses to
    replace a change made elsewhere meanwhile.

    Args:
        region: The rebuilt Settings pane, its new baseline taken.
        kept: What ``take_unsaved_text`` read.
    """
    card = _card(region)
    if kept is None or card is None or card.name != kept.workspace_id:
        return
    for control_id, (text, selection) in kept.fields.items():
        for control in card.query(f"#{control_id}").results((Input, TextArea)):
            if isinstance(control, TextArea):
                control.load_text(text)
            else:
                control.value = text
                # Focus coming back must not select it all for the next key.
                control.select_on_focus = False
            control.selection = selection
    for editor in card.query(_SettingsWorkspaceDescription):
        if kept.record is not None:
            typed_over = {
                name: getattr(kept.record, name)
                for name, control_id in (("name", _NAME), ("description", _DESCRIPTION))
                if control_id in kept.fields
            }
            editor.original_workspace = replace(editor.original_workspace, **typed_over)
    for index in card.query(ProjectIndexBindingCard):
        if index.binding_id in kept.index_choices:
            with suppress(QueryError):  # never leave the pane half rebuilt
                index.put_back_choices(kept.index_choices[index.binding_id])


def clear_added_ssh_fields(screen: SettingsScreen, added: tuple[str, ...]) -> None:
    """Empty the SSH fields an add just used, but not text typed since.

    Args:
        screen: The Settings screen.
        added: The target, path and Python submitted.
    """
    for name, value in zip(("target", "path", "python"), added):
        for control in screen.query(f"#settings-workspace-ssh-{name}").results(Input):
            if control.value.strip() == value:
                control.value = ""


def has_unsaved_text(screen: SettingsScreen) -> bool:
    """Whether the showing Workspaces pane holds text not saved or added yet.

    Args:
        screen: The Settings screen.

    Returns:
        False on another category and when every field shows what it opened
        with; True otherwise, also when the check cannot tell (keep what is on
        screen).
    """
    if screen._active_category_id() is not SettingsCategoryId.WORKSPACES:
        return False
    try:
        return pane_dirty(
            screen, PANES[SettingsCategoryId.WORKSPACES], delivered=False
        )
    except Exception:  # noqa: BLE001 - unknown: keep what is on screen
        return True


def _after_unsaved_text(screen: SettingsScreen, open_card: Callable[[], None]) -> None:
    """Run ``open_card``, asking first when it would drop unsaved text."""
    if not has_unsaved_text(screen):
        open_card()
        return
    if screen.app.screen is not screen:
        return  # already asking

    def answered(discard: bool | None) -> None:
        if discard and screen.is_attached:
            screen.query(_CARD).add_class(_DISCARDED)
            open_card()

    screen.app.push_screen(
        ConfirmationDialog(
            title="Discard unsaved workspace changes?",
            message="The open workspace has changes that are not saved, added or "
            "applied. Opening a workspace from the list drops them.\n\n"
            "Stay to keep them, or discard them.",
            confirm_label="Discard",
            cancel_label="Stay",
        ),
        answered,
    )


def open_workspace_row(screen: SettingsScreen, event: Button.Pressed) -> None:
    """Select a workspace row, then refresh so its card renders (task 9)."""
    event.stop()
    workspace_id = str(event.button.id or "").removeprefix("settings-workspace-row-")
    if not workspace_id:
        return

    def open_card() -> None:
        screen._discard_workspace_memory_confirmation()
        screen._settings_selected_workspace_id = workspace_id
        screen._settings_workspaces_result = ""
        screen._settings_workspace_assistant_result = None
        screen._refresh_settings_workspaces_pane()

    _after_unsaved_text(screen, open_card)


def view_archived_workspace(screen: SettingsScreen, event: Button.Pressed) -> None:
    """Show archived workspaces and select the retained recovery receipt."""
    event.stop()

    def open_card() -> None:
        screen._settings_show_archived_workspaces = True
        receipt = getattr(screen, "_settings_workspace_archive_receipt", None)
        if receipt is not None:
            screen._settings_selected_workspace_id = receipt.workspace_id
        screen._refresh_settings_workspaces_pane()

    _after_unsaved_text(screen, open_card)
