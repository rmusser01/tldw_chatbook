"""SSH workspace folder binding rendering, feedback, and re-probe helpers (WF14)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from textual.app import ComposeResult
from textual.containers import Horizontal
from textual.css.query import QueryError
from textual.widgets import Button, Input, Static

from ...app_services import read_workspace_registry
from ...Workspaces.registry_service import WorkspaceRegistryServiceError
from .workspace_details import clear_added_ssh_fields

if TYPE_CHECKING:
    from ..Screens.settings_screen import SettingsScreen


def render_workspace_ssh_bindings(
    screen: SettingsScreen,
    registry: Any,
    workspace_id: str,
) -> ComposeResult:
    """Render SSH folder bindings, trust lines, per-row actions, and add form."""
    from ...Tools.remote_binding_status import cached_status_display
    from ...Tools.remote_workspace_executor import ssh_binding_identity

    yield Static(
        "SSH folders (remote agent file-tool access)", classes="destination-section"
    )
    yield Static(
        "SSH folders expose fs_* file tools only (no shell, git, keyword indexing, "
        "or /workflow planning). Uses ~/.ssh/config & ssh-agent (BatchMode) and "
        "remote python3 ≥ 3.10.",
        classes="settings-detail-row",
        markup=False,
    )
    for binding in registry.list_ssh_bindings(workspace_id):
        access = binding.metadata.get("access", "ro")
        status_text = cached_status_display(binding.binding_id)
        yield Static(
            f"{binding.locator} [{access}] {status_text}",
            id=f"settings-workspace-ssh-{binding.binding_id}",
            classes="settings-detail-row",
            markup=False,
        )
        expected_fingerprint, host_key = ssh_binding_identity(binding.metadata)
        if expected_fingerprint:
            if host_key is not None:
                resolved_user, resolved_host, resolved_port = host_key
                resolved_prefix = f"{resolved_user}@" if resolved_user else ""
                trust_text = (
                    f"  Pinned host: {resolved_prefix}{resolved_host}:{resolved_port}"
                    f" · fp {expected_fingerprint[:12]}… ([console_ssh])"
                )
            else:
                trust_text = (
                    f"  Pinned destination fp {expected_fingerprint[:12]}…"
                    " ([console_ssh])"
                )
        else:
            trust_text = "  Destination identity unpinned ([console_ssh])"
        yield Static(
            trust_text,
            id=f"settings-workspace-ssh-trust-{binding.binding_id}",
            classes="settings-detail-row settings-workspace-ssh-meta",
            markup=False,
        )
        with Horizontal(
            classes="settings-input-row settings-workspace-ssh-row-actions"
        ):
            reprobe_button = Button(
                "Re-probe",
                id=f"settings-workspace-ssh-reprobe-{binding.binding_id}",
                classes="settings-workspace-ssh-reprobe",
                compact=True,
            )
            reprobe_button.binding_id = binding.binding_id
            yield reprobe_button
            toggle_button = Button(
                "Allow write" if access != "rw" else "Read-only",
                id=f"settings-workspace-ssh-toggle-{binding.binding_id}",
                classes="settings-workspace-ssh-toggle",
                compact=True,
            )
            toggle_button.binding_id = binding.binding_id
            yield toggle_button
            remove_button = Button(
                "Remove",
                id=f"settings-workspace-ssh-remove-{binding.binding_id}",
                classes="settings-workspace-ssh-remove",
                compact=True,
            )
            remove_button.binding_id = binding.binding_id
            yield remove_button
        yield screen._workspace_ssh_result_widget(workspace_id, binding.binding_id)
    with Horizontal(classes="settings-input-row settings-workspace-ssh-field-row"):
        yield Static(
            "Target",
            classes="settings-input-label settings-workspace-ssh-label",
        )
        yield Input(
            placeholder="user@host[:port] or alias",
            id="settings-workspace-ssh-target",
            classes="settings-compact-input",
        )
    with Horizontal(classes="settings-input-row settings-workspace-ssh-field-row"):
        yield Static(
            "Remote path",
            classes="settings-input-label settings-workspace-ssh-label",
        )
        yield Input(
            placeholder="/absolute/remote/path",
            id="settings-workspace-ssh-path",
            classes="settings-compact-input",
        )
    with Horizontal(classes="settings-input-row settings-workspace-ssh-field-row"):
        yield Static(
            "Remote Python",
            classes="settings-input-label settings-workspace-ssh-label",
        )
        yield Input(
            placeholder="python3 (default)",
            id="settings-workspace-ssh-python",
            classes="settings-compact-input",
        )
    with Horizontal(classes="settings-input-row settings-workspace-ssh-actions"):
        yield Button(
            "Access: read-only"
            if screen._settings_workspace_ssh_access_choice != "rw"
            else "Access: read-write",
            id="settings-workspace-ssh-access",
            compact=True,
        )
        yield Button(
            "Add SSH folder",
            id="settings-workspace-ssh-add",
            compact=True,
            disabled=screen._settings_workspace_ssh_adding is not None,
        )
    yield screen._workspace_ssh_result_widget(workspace_id)


def set_workspace_ssh_result(
    screen: SettingsScreen, text: str, binding_id: str | None = None
) -> None:
    """Publish SSH-editor feedback without recomposing a rejected draft."""
    workspace_id = screen._settings_selected_workspace_id
    if not workspace_id:
        return
    screen._settings_workspace_ssh_result = (workspace_id, binding_id, text)
    for result in screen.query(".settings-workspace-ssh-result"):
        result.update("")
    suffix = f"-{binding_id}" if binding_id else ""
    selector = f"#settings-workspace-ssh-result{suffix}"
    screen._set_static_text(selector, text)
    if text.strip():
        try:
            screen.query_one(selector).scroll_visible(animate=False)
        except QueryError:
            pass
        screen.call_after_refresh(
            screen._reveal_workspace_ssh_result,
            screen._settings_workspace_ssh_result,
        )


def reveal_workspace_ssh_result(
    screen: SettingsScreen, result: tuple[str, str | None, str]
) -> None:
    """Reveal the SSH feedback line after layout settles."""
    if not screen.is_attached or screen._settings_workspace_ssh_result != result:
        return
    workspace_id, binding_id, text = result
    if screen._settings_selected_workspace_id != workspace_id or not text.strip():
        return
    suffix = f"-{binding_id}" if binding_id else ""
    try:
        screen.query_one(f"#settings-workspace-ssh-result{suffix}").scroll_visible(
            animate=False
        )
    except QueryError:
        pass


def handle_workspace_ssh_add_finished(
    screen: SettingsScreen,
    workspace_id: str,
    binding: Any,
    allow_write: bool,
    error: str | None,
) -> None:
    """UI-thread tail of SSH folder add, once the card is whole.

    During a pane swap the fields and the button it changes are half replaced:
    the kept text would come back over the cleared fields, and a button not
    mounted yet would stay disabled.
    """
    result = (screen, workspace_id, binding, allow_write, error)
    if screen._category_pane_swap_pending:
        screen._after_category_panes(_finish_ssh_add, *result)
    else:
        _finish_ssh_add(*result)


def _finish_ssh_add(
    screen: SettingsScreen,
    workspace_id: str,
    binding: Any,
    allow_write: bool,
    error: str | None,
) -> None:
    """Re-enable the button, report, refresh and probe."""
    added = screen._settings_workspace_ssh_adding
    screen._settings_workspace_ssh_adding = None
    if not screen.is_attached:
        return
    old_add_buttons = list(screen.query("#settings-workspace-ssh-add"))
    if screen._settings_selected_workspace_id != workspace_id:
        for button in old_add_buttons:
            button.disabled = False
        return
    if error is not None or binding is None:
        for button in old_add_buttons:
            button.disabled = False
        screen._set_workspace_ssh_result(error or "Could not add the SSH folder.")
        return
    access_word = "read-write" if allow_write else "read-only"
    screen._set_workspace_ssh_result(
        f"SSH folder added ({access_word}). Probing host…"
    )
    clear_added_ssh_fields(screen, added or ())
    screen._refresh_settings_workspaces_pane()

    def _finish_add_reenable(buttons: list[Any]) -> None:
        if not screen.is_attached:
            return
        for button in buttons:
            button.disabled = False
        for button in screen.query("#settings-workspace-ssh-add"):
            button.disabled = False

    screen._after_category_panes(_finish_add_reenable, old_add_buttons)
    screen._probe_settings_workspace_ssh_binding(
        workspace_id,
        str(binding.binding_id),
        str(binding.locator),
        str(binding.metadata.get("python") or "python3"),
        dict(binding.metadata),
    )


def handle_workspace_ssh_reprobe(
    screen: SettingsScreen, event: Button.Pressed
) -> None:
    """Re-probe a bound SSH folder off the UI thread and refresh status."""
    event.stop()
    workspace_id = screen._settings_selected_workspace_id
    if not workspace_id:
        return
    registry = read_workspace_registry(screen.app_instance)
    if registry is None:
        return
    binding_id = str(getattr(event.button, "binding_id", "") or "")
    if not binding_id:
        return
    from ...Tools.remote_workspace_transport import (
        SSH_UNAVAILABLE_MESSAGE,
        ssh_available,
    )

    if not ssh_available():
        screen._set_workspace_ssh_result(SSH_UNAVAILABLE_MESSAGE, binding_id)
        return
    try:
        bindings = registry.list_ssh_bindings(workspace_id)
    except WorkspaceRegistryServiceError as exc:
        screen._set_workspace_ssh_result(str(exc), binding_id)
        return
    current = next(
        (binding for binding in bindings if binding.binding_id == binding_id),
        None,
    )
    if current is None:
        return
    event.button.disabled = True
    screen._set_workspace_ssh_result("Probing host…", binding_id)
    screen._probe_settings_workspace_ssh_binding(
        workspace_id,
        str(current.binding_id),
        str(current.locator),
        str(current.metadata.get("python") or "python3"),
        dict(current.metadata),
    )


def handle_workspace_ssh_toggle_access(
    screen: SettingsScreen, event: Button.Pressed
) -> None:
    """Flip an SSH binding between read-only and read-write (Task 20)."""
    event.stop()
    workspace_id = screen._settings_selected_workspace_id
    if not workspace_id:
        return
    registry = read_workspace_registry(screen.app_instance)
    if registry is None:
        return
    binding_id = str(getattr(event.button, "binding_id", "") or "")
    if not binding_id:
        return
    try:
        bindings = registry.list_ssh_bindings(workspace_id)
    except WorkspaceRegistryServiceError as exc:
        screen._set_workspace_ssh_result(str(exc), binding_id)
        return
    current = next(
        (binding for binding in bindings if binding.binding_id == binding_id),
        None,
    )
    if current is None:
        return
    allow_write = current.metadata.get("access") != "rw"
    try:
        registry.set_ssh_binding_access(binding_id, allow_write=allow_write)
    except WorkspaceRegistryServiceError as exc:
        screen._set_workspace_ssh_result(str(exc), binding_id)
        return
    screen._set_workspace_ssh_result(
        "SSH folder access: read-write."
        if allow_write
        else "SSH folder access: read-only.",
        binding_id,
    )
    screen._refresh_settings_workspaces_pane()


def handle_workspace_ssh_remove(
    screen: SettingsScreen, event: Button.Pressed
) -> None:
    """Unbind an SSH remote root from the selected workspace (Task 20)."""
    event.stop()
    registry = read_workspace_registry(screen.app_instance)
    if registry is None:
        return
    binding_id = str(getattr(event.button, "binding_id", "") or "")
    if not binding_id:
        return
    try:
        registry.remove_runtime_binding(binding_id)
    except WorkspaceRegistryServiceError as exc:
        screen._set_workspace_ssh_result(str(exc), binding_id)
        return
    screen._set_workspace_ssh_result("SSH folder removed.")
    screen._refresh_settings_workspaces_pane()
    screen._after_category_panes(
        screen._restore_category_pane_focus, "settings-workspace-ssh-add"
    )
