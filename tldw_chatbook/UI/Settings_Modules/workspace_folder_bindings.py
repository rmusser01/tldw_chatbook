"""Folder binding and project-index composition for the Settings workspace card."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from textual.app import ComposeResult
from textual.containers import Horizontal
from textual.widgets import Button, Input, Static

from ...state.settings_config_models import SettingsCategoryId
from ...Workspaces.models import DEFAULT_WORKSPACE_ID, RuntimeBindingStatus
from ...Workspaces.registry_service import (
    LocalWorkspaceRegistryService,
    binding_exclusion_entries,
)

if TYPE_CHECKING:
    from ..Screens.settings_screen import SettingsScreen


#: Deep-link ``focus`` values (TASK-47862): the control that fixes a
#: "no folder" or "read-only folder" message.
FOCUS_ADD_FOLDER = "add_folder"
FOCUS_ALLOW_WRITE = "allow_write"
FOCUS_CREATE_WORKSPACE = "create_workspace"

#: Folder refusals (review of TASK-47862): copy, and the control that fixes it,
#: keyed by why Show Files or a folder lock's Settings button cannot help.
#: ``None`` focus: no navigation.
WORKSPACE_FILES_REFUSALS: dict[str | None, tuple[str, str | None]] = {
    "no_folders": (
        "No folders yet. Opening Settings ▸ Workspaces to add one.",
        FOCUS_ADD_FOLDER,
    ),
    "default": (
        "Folders belong to a named workspace. Create one in Settings ▸ "
        "Workspaces to add a folder.",
        FOCUS_CREATE_WORKSPACE,
    ),
    "archived": (
        "This workspace is archived. Restore it in Settings ▸ Workspaces to "
        "use its folders.",
        None,
    ),
    "missing": ("This workspace no longer exists, so it has no folders.", None),
    None: ("Couldn't read this workspace's folders. Try again.", None),
}


def refuse_workspace_files(
    screen: Any, notify: Any, workspace_id: str, resolution: Any, *, expected_available: bool
) -> bool:
    """Explain why Show Files cannot open, deep-linking only to a real fix.

    Args:
        screen: Screen that posts the navigation message.
        notify: The app's ``notify``.
        workspace_id: Workspace the user asked to inspect.
        resolution: The visit resolution, a refusal reason string, or ``None``.
        expected_available: The route advertised a folder, so an empty
            resolution still opens the modal's recovery view.

    Returns:
        ``True`` when the visit was refused here.
    """
    reason = resolution if resolution is None or isinstance(resolution, str) else (
        "no_folders" if not resolution.had_bindings and not expected_available else ""
    )
    if reason == "":
        return False
    copy, focus = WORKSPACE_FILES_REFUSALS[reason]
    notify(copy, severity="warning")
    if focus is not None:
        open_workspace_settings(screen, workspace_id, focus=focus)
    return True


def is_default_workspace(workspace_id: str | None) -> bool:
    """Whether ``workspace_id`` is Default in either spelling (unset, the
    Console session's ``"global"``, or the registry's Default row)."""
    from ...Chat.console_chat_models import CONSOLE_GLOBAL_WORKSPACE_ID
    from ...Workspaces.display_state import normalized_console_workspace_id

    return normalized_console_workspace_id(
        workspace_id, global_workspace_id=CONSOLE_GLOBAL_WORKSPACE_ID
    ) == DEFAULT_WORKSPACE_ID


def open_folder_lock_settings(screen: Any, app: Any, session: Any, *, focus: str) -> None:
    """Deep-link a folder lock to its fix, only where Settings can fix it.

    A chat with no session yet belongs to the active workspace. An archived,
    deleted or unreadable workspace has no folder controls in Settings, so it
    gets the Show Files refusal copy instead and nothing opens.

    Args:
        screen: Screen that posts the navigation message.
        app: The app, for ``workspace_registry_service`` and ``notify``; may
            be ``None``.
        session: The chat session, or ``None`` before the chat has one.
        focus: The ``FOCUS_*`` control that fixes the lock.
    """
    registry = getattr(app, "workspace_registry_service", None)
    reason: str | None = ""
    try:
        if session is None and registry is not None:
            workspace_id = getattr(registry.get_active_workspace(), "workspace_id", None)
        else:
            workspace_id = getattr(session, "workspace_id", None)
        if is_default_workspace(workspace_id):
            workspace_id = None
        else:
            workspace = registry.get_workspace(workspace_id)
            reason = "missing" if workspace is None else "archived" if workspace.archived else ""
    except Exception:  # noqa: BLE001 - unreadable: say so, open nothing
        reason = None
    if reason != "":
        if callable(notify := getattr(app, "notify", None)):
            notify(WORKSPACE_FILES_REFUSALS[reason][0], severity="warning")
        return
    open_workspace_settings(screen, workspace_id, focus=focus)


class AskAgainAboutProjectInstructionsButton(Button):
    """Forget one workspace's remembered project-instruction consent.

    ADR-317 amendment (TASK-47859): a Proceed is remembered per workspace,
    folder set and destination; this is the way to take it back. The button
    handles its own press so the Settings screen does not grow.
    """

    LABEL = "Ask again about project instructions"
    CLEARED = "New chats in this workspace will ask about project instructions again."
    FAILED = "Couldn't forget the remembered answer. Try again."

    def __init__(self, workspace_id: str) -> None:
        super().__init__(
            self.LABEL, id="settings-workspace-instructions-ask-again", compact=True
        )
        self.workspace_id = workspace_id
        self.tooltip = "The next new chat shows the project-instructions notice again."

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        screen = self.screen
        app = getattr(screen, "app_instance", None) or self.app
        registry = getattr(app, "workspace_registry_service", None)
        try:
            registry.db.clear_project_instruction_acknowledgements(self.workspace_id)
        except Exception:  # noqa: BLE001 - report it; nothing else changes
            screen._set_workspace_folder_result(self.FAILED)
            return
        screen._set_workspace_folder_result(self.CLEARED)


def open_workspace_settings(
    screen: Any, workspace_id: str | None, *, focus: str | None = None
) -> None:
    """Post a deep link to one workspace's card in Settings ▸ Workspaces.

    Args:
        screen: Any mounted screen; the app routes the navigation message.
        workspace_id: Workspace whose card opens; ``None`` opens the category.
        focus: A ``FOCUS_*`` value or ``None``. The Default workspace takes no
            folders, so "add a folder" there lands on Create workspace.
    """
    from ...Constants import TAB_SETTINGS
    from ..Navigation.main_navigation import NavigateToScreen

    if is_default_workspace(workspace_id) and focus in (
        FOCUS_ADD_FOLDER,
        FOCUS_CREATE_WORKSPACE,
    ):
        workspace_id, focus = None, FOCUS_CREATE_WORKSPACE
    context: dict[str, str] = {"category": SettingsCategoryId.WORKSPACES.value}
    if workspace_id:
        context["workspace_id"] = workspace_id
    if focus:
        context["focus"] = focus
    screen.post_message(NavigateToScreen(TAB_SETTINGS, screen_context=context))


def navigate_settings_category(
    screen: SettingsScreen, category: str, context: Mapping[str, object]
) -> None:
    """Open the category and focus an explicitly requested workspace control."""
    screen._clear_navigation_provider_context()
    workspace_id = context.get("workspace_id")
    binding_id = context.get("binding_id")
    focus = context.get("focus")
    if category != SettingsCategoryId.WORKSPACES.value or not isinstance(
        workspace_id, str
    ):
        screen._select_category(category, restore_focus=True)
        if focus == FOCUS_CREATE_WORKSPACE:
            screen._after_category_panes(_focus_workspace_folder, screen, None, focus)
        return

    screen._settings_selected_workspace_id = workspace_id
    already_selected = screen.active_category == category
    screen._select_category(category, restore_focus=True)
    if already_selected:
        screen._refresh_settings_workspaces_pane()
    screen._after_category_panes(
        _focus_workspace_folder,
        screen,
        binding_id if isinstance(binding_id, str) else None,
        focus if isinstance(focus, str) else None,
    )


def _focus_workspace_folder(
    screen: SettingsScreen, binding_id: str | None, focus: str | None = None
) -> None:
    from ...Widgets.Settings_Widgets.project_index_binding_card import ProjectIndexBindingCard

    if focus == FOCUS_CREATE_WORKSPACE:
        for button in screen.query("#settings-workspace-create"):
            button.focus()
            return
    if focus == FOCUS_ADD_FOLDER:
        for field in screen.query("#settings-workspace-folder-path"):
            field.focus()
            return
    if focus == FOCUS_ALLOW_WRITE:
        # The first folder still read-only.
        for toggle in screen.query(
            ".settings-workspace-folder-toggle, .settings-workspace-ssh-toggle"
        ):
            if str(toggle.label) == "Allow write":
                toggle.focus()
                return
    if binding_id is None:
        return
    for card in screen.query(ProjectIndexBindingCard):
        if card.binding_id == binding_id:
            card.query_one(".project-index-prefixes", Input).focus()
            return


def render_workspace_folder_bindings(
    self: SettingsScreen,
    registry: LocalWorkspaceRegistryService,
    workspace_id: str,
) -> ComposeResult:
    """Render the folder-bindings editor for the selected workspace (task 10).

    One row per bound folder with its access level and freshness
    (recomputed from disk by `list_folder_bindings`), a per-row
    ro/rw toggle and remove button, then an add row. Below each
    binding sit its exclusion rows (paths the agent cannot see) with
    an Unexclude button each, plus a per-binding "Exclude" input row.
    Toggle/remove buttons stash `binding_id` as a plain attribute at
    compose time (mirrors the conversation browser's `conversation_id`
    stash) so the handler never has to parse a uuid out of the button
    id; exclusion buttons stash `exclusion_*` attributes instead (the
    Unexclude button shares the folder-remove CSS class, and the
    class-selected folder handler must stay a no-op on it).
    """
    from tldw_chatbook.Widgets.Settings_Widgets.project_index_binding_card import (
        ProjectIndexBindingCard,
    )

    yield Static("Folders (agent file-tool access)", classes="destination-section")
    for binding in registry.list_folder_bindings(workspace_id):
        access = binding.metadata.get("access", "ro")
        freshness = (
            "ready" if binding.status == RuntimeBindingStatus.READY else "missing"
        )
        # TASK-47860: the row names the state, the toggle names the action.
        state = "Read/write" if access == "rw" else "Read-only"
        yield Static(
            f"{binding.locator} · {state} · {freshness}",
            id=f"settings-workspace-folder-{binding.binding_id}",
            classes="settings-detail-row",
            markup=False,
        )
        with Horizontal(classes="settings-input-row"):
            toggle_button = Button(
                "Allow write" if access != "rw" else "Make read-only",
                id=f"settings-workspace-folder-toggle-{binding.binding_id}",
                classes="settings-workspace-folder-toggle",
                compact=True,
            )
            toggle_button.binding_id = binding.binding_id
            yield toggle_button
            remove_button = Button(
                "Remove",
                id=f"settings-workspace-folder-remove-{binding.binding_id}",
                classes="settings-workspace-folder-remove",
                compact=True,
            )
            remove_button.binding_id = binding.binding_id
            yield remove_button
        yield self._workspace_folder_result_widget(workspace_id, binding.binding_id)
        yield ProjectIndexBindingCard(
            binding.binding_id,
            workspace_id=workspace_id,
            root=binding.locator,
            available=binding.status == RuntimeBindingStatus.READY,
        )
        # Defensive reader (never the raw metadata list): malformed
        # persisted exclusions must render as "Excluded (0)" rather than
        # crash pane composition.
        exclusions = binding_exclusion_entries(binding)
        yield Static(
            f"  Excluded ({len(exclusions)}): agent cannot see these",
            classes="settings-detail-row",
        )
        for index, entry in enumerate(exclusions):
            with Horizontal(classes="settings-input-row"):
                yield Static(
                    f"  {entry.path} ({entry.kind})",
                    id=f"settings-workspace-excl-label-{binding.binding_id}-{index}",
                    classes="settings-detail-row",
                )
                unexclude_button = Button(
                    "Unexclude",
                    id=f"settings-workspace-excl-remove-{binding.binding_id}-{index}",
                    classes="settings-workspace-folder-remove",
                    compact=True,
                )
                # ``exclusion_*`` rather than ``binding_id``: the legacy
                # folder-remove class handler also matches this class and
                # reads ``binding_id`` -- these attrs keep it a no-op here.
                unexclude_button.exclusion_binding_id = binding.binding_id
                unexclude_button.exclusion_path = str(entry.path)
                yield unexclude_button
        with Horizontal(classes="settings-input-row"):
            yield Input(
                placeholder="path/to/exclude (relative to folder)",
                id=f"settings-workspace-excl-path-{binding.binding_id}",
                classes="settings-compact-input",
            )
            add_exclusion_button = Button(
                "Exclude",
                id=f"settings-workspace-excl-add-{binding.binding_id}",
                compact=True,
            )
            add_exclusion_button.exclusion_binding_id = binding.binding_id
            yield add_exclusion_button
    with Horizontal(classes="settings-input-row"):
        yield Input(
            placeholder="~/path/to/folder",
            id="settings-workspace-folder-path",
            classes="settings-compact-input",
        )
        yield Button("Add folder", id="settings-workspace-folder-add", compact=True)
    yield self._workspace_folder_result_widget(workspace_id)
    yield AskAgainAboutProjectInstructionsButton(workspace_id)
