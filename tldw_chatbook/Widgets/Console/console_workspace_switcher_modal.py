"""Console workspace switcher modal."""

from __future__ import annotations

from typing import ClassVar, Mapping

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Checkbox, Input, Static

from tldw_chatbook.Widgets.modal_dismissal import SafeModalDismissMixin
from tldw_chatbook.Workspaces.models import DEFAULT_WORKSPACE_ID, WorkspaceRecord

#: TASK-714: the switcher dismisses with an (action, workspace_id) tuple -
#: "switch", "rename", or "archive" - or None on cancel.
WorkspaceSwitcherResult = tuple[str, str]


def workspace_persona_label_suffix(
    app_instance: object, workspace: WorkspaceRecord
) -> str:
    """Return ``" · {persona_label}"`` for a workspace with an available
    default assistant persona, or ``""``.

    Task 11 (workspace-assistant-defaults): the switcher annotates each
    workspace whose effective assistant default resolves ``available``.
    Guarded end to end (missing registry/persona services, lookup errors,
    deleted personas) — any failure is a silent omit, never a broken modal.
    """
    try:
        from tldw_chatbook.Workspaces.assistant_defaults import (
            resolve_effective_assistant_default,
        )

        # task-32804.6 ([W-console-2]): `_open` already fetched these
        # WorkspaceRecords off-thread via `list_workspaces`, so re-reading each
        # one with a synchronous `registry.get_workspace()` per row (~2 ms x N)
        # in `compose()` undid that deliberate offload. The passed-in record
        # already carries `assistant_defaults`; read it straight off.
        defaults = getattr(workspace, "assistant_defaults", None)
        personas = getattr(app_instance, "local_character_persona_service", None)

        def lookup(persona_id: str):
            if personas is None or not hasattr(personas, "get_persona_profile"):
                return None
            try:
                return personas.get_persona_profile(persona_id)
            except Exception:  # noqa: BLE001 - display-only
                return None

        effective = resolve_effective_assistant_default(defaults, lookup)
        if effective.status == "available" and effective.label:
            return f" · {effective.label}"
    except Exception:  # noqa: BLE001 - display-only, degrade silently
        pass
    return ""


class ConsoleWorkspaceSwitcherModal(
    SafeModalDismissMixin, ModalScreen[WorkspaceSwitcherResult | None]
):
    """Choose the active workspace for Console context.

    Args:
        workspaces: Workspace records available for selection in the modal.
        active_workspace_id: Workspace id that should render as the current
            non-actionable row, or ``None`` when no workspace is active.
        ssh_status_chips: Optional ``{workspace_id: chip}`` display suffixes
            (Task 20) — the worst cached status over each workspace's
            ssh-filesystem bindings; workspaces without one stay clean.
    """

    DEFAULT_CSS = """
    ConsoleWorkspaceSwitcherModal {
        align: center middle;
    }

    #console-workspace-switcher-modal {
        width: 64;
        height: auto;
        max-height: 28;
        border: tall $tldw-boundary;
        background: $panel;
        color: $text;
        padding: 1 2;
    }

    #console-workspace-switcher-list {
        height: auto;
        max-height: 18;
        margin: 1 0;
    }

    .console-workspace-switcher-row {
        width: 100%;
        height: 3;
        min-height: 3;
    }

    /* TASK-714: the option shares its row with compact Rename/Archive
       buttons - 1fr (not 100%) so the lifecycle controls keep real width
       instead of being pushed past the modal clip (the TASK-712 failure
       class). */
    .console-workspace-switcher-option {
        width: 1fr;
        height: 3;
        min-height: 3;
        margin: 0;
    }

    .console-workspace-switcher-lifecycle {
        width: auto;
        min-width: 9;
        height: 3;
        min-height: 3;
        margin: 0 0 0 1;
    }

    .console-workspace-switcher-current {
        content-align: center middle;
        background: $surface;
        color: $text;
        text-style: bold;
    }

    #console-workspace-switcher-actions {
        height: 3;
        min-height: 3;
        align-horizontal: right;
    }

    #console-workspace-switcher-cancel {
        width: 10;
        min-width: 10;
        height: 3;
        min-height: 3;
    }
    """

    SAFE_MODAL_CONTENT = "#console-workspace-switcher-modal"
    BINDINGS = [
        ("escape", "request_safe_cancel", "Cancel"),
        # Row-wise vertical navigation; Left/Right or Tab step across row actions.
        ("down", "focus_row_down", "Next row"),
        ("up", "focus_row_up", "Previous row"),
        ("left", "focus_row_left", "Previous action"),
        ("right", "focus_row_right", "Next action"),
    ]

    # TASK-722: land focus on the first actionable workspace option so the
    # modal is operable start-to-finish without a pointer (Enter selects).
    AUTO_FOCUS = "Button.console-workspace-switcher-option"

    def __init__(
        self,
        *,
        workspaces: tuple[WorkspaceRecord, ...],
        active_workspace_id: str | None,
        show_archived: bool = False,
        ssh_status_chips: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__()
        self._workspaces = workspaces
        self._active_workspace_id = active_workspace_id
        self._show_archived = show_archived
        # Task 20 (SSH bindings): optional {workspace_id: chip} pairs —
        # the worst cached status of the workspace's ssh bindings ("ssh:
        # unreachable (...)"), appended to the row's display name like
        # the assistant-default suffix. Listing/labeling only.
        self._ssh_status_chips = dict(ssh_status_chips or {})

    def compose(self) -> ComposeResult:
        with Vertical(id="console-workspace-switcher-modal"):
            yield Static("Change Workspace", classes="console-modal-header")
            yield Static(
                "Switching changes Console context only; Library and Notes stay globally visible.",
                id="console-workspace-switcher-copy",
                markup=False,
            )
            yield Checkbox(
                "Show archived",
                self._show_archived,
                id="console-workspace-show-archived",
            )
            with VerticalScroll(id="console-workspace-switcher-list"):
                for index, workspace in enumerate(self._workspaces):
                    row = Horizontal(classes="console-workspace-switcher-row")
                    row.display = not workspace.archived or self._show_archived
                    with row:
                        # ADR-027 (TASK-723): the switcher and the browser
                        # must tell one story - Default holds everyday chats
                        # (the browser's Chats section), named workspaces get
                        # grouped contexts.
                        display_name = (
                            f"{workspace.name} (everyday chats)"
                            if workspace.workspace_id == DEFAULT_WORKSPACE_ID
                            else workspace.name
                        )
                        # Task 11: annotate workspaces whose effective
                        # default assistant resolves available; silent omit
                        # otherwise (helper degrades on any lookup failure).
                        display_name += workspace_persona_label_suffix(
                            self.app, workspace
                        )
                        # Task 20: a degraded ssh binding warns on the row
                        # (worst cached state); healthy rows stay clean.
                        ssh_chip = self._ssh_status_chips.get(
                            str(workspace.workspace_id)
                        )
                        if ssh_chip:
                            display_name += f" · {ssh_chip}"
                        if workspace.archived:
                            yield Static(
                                f"(archived) {display_name}",
                                classes="console-workspace-switcher-option",
                                markup=False,
                            )
                            yield Button(
                                "Restore",
                                id=f"console-workspace-restore-{index}",
                                classes="console-workspace-switcher-lifecycle",
                                compact=True,
                            )
                            yield Button(
                                "Restore as…",
                                id=f"console-workspace-restore_as-{index}",
                                classes="console-workspace-switcher-lifecycle",
                                compact=True,
                            )
                            continue
                        if workspace.workspace_id == self._active_workspace_id:
                            yield Static(
                                f"{display_name} (current)",
                                id=f"console-workspace-switch-current-{index}",
                                classes=(
                                    "console-workspace-switcher-option "
                                    "console-workspace-switcher-current"
                                ),
                                markup=False,
                            )
                        else:
                            button = Button(
                                Text(display_name),
                                id=f"console-workspace-switch-{index}",
                                classes="console-workspace-switcher-option",
                                compact=True,
                            )
                            button.tooltip = (
                                f"Use {workspace.name} as the active Console workspace"
                            )
                            yield button
                        # TASK-714: lifecycle controls. The built-in Default
                        # workspace keeps its identity (rail copy and runtime
                        # rules reference it by name), so it gets neither.
                        if workspace.workspace_id != DEFAULT_WORKSPACE_ID:
                            rename = Button(
                                "Rename",
                                id=f"console-workspace-rename-{index}",
                                classes="console-workspace-switcher-lifecycle",
                                compact=True,
                            )
                            rename.tooltip = f"Rename {workspace.name}"
                            yield rename
                            archive = Button(
                                "Archive",
                                id=f"console-workspace-archive-{index}",
                                classes="console-workspace-switcher-lifecycle",
                                compact=True,
                            )
                            archive.tooltip = (
                                f"Archive {workspace.name}. Its conversations "
                                "stay saved and remain visible in Library."
                            )
                            yield archive
            with Horizontal(id="console-workspace-switcher-actions"):
                yield Button(
                    "Cancel", id="console-workspace-switcher-cancel", compact=True
                )

    def _focus_rows(self) -> list[list[Button | Checkbox]]:
        """Return visible focusable controls grouped by vertical row."""
        rows: list[list[Button | Checkbox]] = []
        show_archived = self.query("#console-workspace-show-archived")
        if show_archived:
            checkbox = show_archived.first(Checkbox)
            if checkbox.display and not checkbox.disabled and checkbox.can_focus:
                rows.append([checkbox])
        for row in self.query(".console-workspace-switcher-row"):
            if not row.display:
                continue
            controls: list[Button | Checkbox] = [
                button
                for button in row.query(Button)
                if button.display and not button.disabled and button.can_focus
            ]
            if controls:
                rows.append(controls)
        cancel = self.query("#console-workspace-switcher-cancel")
        if cancel:
            cancel_btn = cancel.first(Button)
            if cancel_btn.display and not cancel_btn.disabled and cancel_btn.can_focus:
                rows.append([cancel_btn])
        return rows

    def _move_focus_row(self, delta: int) -> None:
        rows = self._focus_rows()
        if not rows:
            return
        focused = self.focused
        current_index = next(
            (idx for idx, controls in enumerate(rows) if focused in controls),
            None,
        )
        if current_index is None:
            target = rows[0][0] if delta > 0 else rows[-1][0]
        else:
            target = rows[(current_index + delta) % len(rows)][0]
        target.focus()

    def _move_focus_in_row(self, delta: int) -> None:
        rows = self._focus_rows()
        focused = self.focused
        for controls in rows:
            if focused in controls:
                if len(controls) > 1:
                    col = controls.index(focused)
                    controls[(col + delta) % len(controls)].focus()
                return

    def action_focus_row_down(self) -> None:
        self._move_focus_row(1)

    def action_focus_row_up(self) -> None:
        self._move_focus_row(-1)

    def action_focus_row_right(self) -> None:
        self._move_focus_in_row(1)

    def action_focus_row_left(self) -> None:
        self._move_focus_in_row(-1)

    @on(Checkbox.Changed, "#console-workspace-show-archived")
    def _toggle_archived(self, event: Checkbox.Changed) -> None:
        event.stop()
        self._show_archived = event.value
        for row, workspace in zip(
            self.query(".console-workspace-switcher-row"), self._workspaces
        ):
            row.display = not workspace.archived or event.value

    @on(Button.Pressed, "#console-workspace-switcher-cancel")
    async def _cancel(self, event: Button.Pressed) -> None:
        event.stop()
        await self.request_safe_cancel(source="button")

    def _workspace_at(self, button_id: str) -> WorkspaceRecord | None:
        try:
            index = int(button_id.rsplit("-", 1)[-1])
        except ValueError:
            return None
        if 0 <= index < len(self._workspaces):
            return self._workspaces[index]
        return None

    @on(Button.Pressed, ".console-workspace-switcher-option")
    def _select_workspace(self, event: Button.Pressed) -> None:
        event.stop()
        workspace = self._workspace_at(event.button.id or "")
        if workspace is not None:
            self.dismiss(("switch", workspace.workspace_id))

    @on(Button.Pressed, ".console-workspace-switcher-lifecycle")
    def _lifecycle_action(self, event: Button.Pressed) -> None:
        event.stop()
        button_id = event.button.id or ""
        workspace = self._workspace_at(button_id)
        if workspace is None:
            return
        action = button_id.removeprefix("console-workspace-").rsplit("-", 1)[0]
        self.dismiss((action, workspace.workspace_id))


class ConsoleWorkspaceRenameModal(SafeModalDismissMixin, ModalScreen[str | None]):
    """Prompt for a new workspace name (TASK-714)."""

    DEFAULT_CSS = """
    ConsoleWorkspaceRenameModal {
        align: center middle;
    }

    #console-workspace-rename-modal {
        width: 56;
        height: auto;
        border: tall $tldw-boundary;
        background: $panel;
        color: $text;
        padding: 1 2;
    }

    #console-workspace-rename-input {
        width: 100%;
        margin: 1 0 0 0;
    }

    #console-workspace-rename-error {
        height: auto;
        min-height: 1;
        color: $text-error;
    }

    #console-workspace-rename-actions {
        height: 3;
        min-height: 3;
        margin: 1 0 0 0;
        align-horizontal: right;
    }
    """

    SAFE_MODAL_CONTENT = "#console-workspace-rename-modal"
    BINDINGS = [("escape", "request_safe_cancel", "Cancel")]

    AUTO_FOCUS = "#console-workspace-rename-input"

    def __init__(self, *, current_name: str, restoring: bool = False) -> None:
        super().__init__()
        self._current_name = current_name
        self._restoring = restoring

    def compose(self) -> ComposeResult:
        with Vertical(id="console-workspace-rename-modal"):
            yield Static(
                "Restore workspace as" if self._restoring else "Rename Workspace",
                classes="console-modal-header",
            )
            yield Input(
                value=self._current_name,
                id="console-workspace-rename-input",
                placeholder="Workspace name",
            )
            error = Static("", id="console-workspace-rename-error", markup=False)
            error.display = False
            yield error
            with Horizontal(id="console-workspace-rename-actions"):
                yield Button(
                    "Cancel", id="console-workspace-rename-cancel", compact=True
                )
                yield Button(
                    "Restore" if self._restoring else "Save",
                    id="console-workspace-rename-save",
                    compact=True,
                )

    def _submit(self) -> None:
        input_widget = self.query_one("#console-workspace-rename-input", Input)
        value = input_widget.value.strip()
        if value:
            self.dismiss(value)
            return
        error = self.query_one("#console-workspace-rename-error", Static)
        error.update("Workspace name cannot be blank.")
        error.display = True
        input_widget.focus()

    @on(Input.Changed, "#console-workspace-rename-input")
    def _input_changed(self, event: Input.Changed) -> None:
        event.stop()
        if self.query("#console-workspace-rename-error"):
            error = self.query_one("#console-workspace-rename-error", Static)
            if error.display:
                error.update("")
                error.display = False

    @on(Button.Pressed, "#console-workspace-rename-cancel")
    async def _cancel(self, event: Button.Pressed) -> None:
        event.stop()
        await self.request_safe_cancel(source="button")

    @on(Button.Pressed, "#console-workspace-rename-save")
    def _save(self, event: Button.Pressed) -> None:
        event.stop()
        self._submit()

    @on(Input.Submitted, "#console-workspace-rename-input")
    def _submitted(self, event: Input.Submitted) -> None:
        event.stop()
        self._submit()


class WorkspaceArchiveReceiptModal(SafeModalDismissMixin, ModalScreen[str | None]):
    """Persistent recovery choices, dismissed only by deliberate interaction."""

    BUNDLED_CSS = """
    WorkspaceArchiveReceiptModal { align: center middle; }
    #workspace-archive-receipt { width: 60; height: auto; border: tall $primary;
        background: $surface; padding: 1 2; }
    #workspace-archive-receipt-actions { height: 3; }
    #workspace-archive-receipt-actions Button.workspace-archive-receipt-modal-button { width: auto; min-width: 8; margin-right: 1; }
    """
    SAFE_MODAL_CONTENT = "#workspace-archive-receipt"
    BINDINGS: ClassVar = [("escape", "request_safe_cancel", "Done")]
    AUTO_FOCUS = "#workspace-archive-undo"

    def __init__(
        self, *, name: str, kind: str = "Workspace", description: str | None = None
    ) -> None:
        super().__init__()
        self._name = name
        self._kind = kind
        self._description = description

    def compose(self) -> ComposeResult:
        with Vertical(id="workspace-archive-receipt"):
            yield Static(
                f"{self._kind} archived", classes="console-modal-header", markup=False
            )
            yield Static(
                self._description
                if self._description is not None
                else f"{self._name} is archived. Saved conversations stay in Library. Restore it here or with Show archived in the workspace switcher.",
                markup=False,
            )
            with Horizontal(id="workspace-archive-receipt-actions"):
                yield Button(
                    "Undo",
                    id="workspace-archive-undo",
                    compact=True,
                    classes="workspace-archive-receipt-modal-button",
                )
                yield Button(
                    "View archived",
                    id="workspace-archive-view",
                    compact=True,
                    classes="workspace-archive-receipt-modal-button",
                )
                yield Button(
                    "Done",
                    id="workspace-archive-done",
                    compact=True,
                    classes="workspace-archive-receipt-modal-button",
                )

    @on(Button.Pressed)
    async def _choose(self, event: Button.Pressed) -> None:
        event.stop()
        if event.button.id == "workspace-archive-done":
            await self.request_safe_cancel(source="button")
        else:
            self.dismiss(
                "undo" if event.button.id == "workspace-archive-undo" else "view"
            )
