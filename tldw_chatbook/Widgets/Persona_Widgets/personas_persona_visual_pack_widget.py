"""Path-free Persona Visual authoring section for the Persona editor."""

from __future__ import annotations

from typing import Any, ClassVar, Literal

from rich.text import Text
from textual import events, on
from textual.app import ComposeResult
from textual.containers import Container, Horizontal, Vertical
from textual.message import Message
from textual.screen import ModalScreen
from textual.widget import Widget
from textual.widgets import Button, Input, Label, OptionList, Select, Static
from textual.widgets.option_list import Option

from ...Persona_Visual.authoring import (
    PersonaVisualDraftInventory,
    PersonaVisualDraftRow,
)
from ...Persona_Visual.contracts import REQUIRED_STATES, RESERVED_STATES
from ..modal_dismissal import SafeModalDismissMixin


class _PersonaVisualStateRequested(Message):
    """Base for a path-free action targeting one visible state."""

    def __init__(self, state: str) -> None:
        self.state = state
        super().__init__()


class PersonaVisualPreviewRequested(_PersonaVisualStateRequested):
    """Ask the screen to resolve only the selected draft state."""


class PersonaVisualReplaceRequested(_PersonaVisualStateRequested):
    """Ask the screen to stage a replacement for the selected state."""


class PersonaVisualClearRequested(_PersonaVisualStateRequested):
    """Ask the screen to clear the selected state in its isolated draft."""


class PersonaVisualAddCustomRequested(Message):
    """Ask the screen to collect and stage one safe custom state."""


class PersonaVisualImportRequested(Message):
    """Ask the screen to import one Persona Visual archive for review."""


class PetdexImportRequested(Message):
    """Review a Petdex source for this saved local Persona."""


class PersonaVisualExportRequested(Message):
    """Export the saved native Buddy with carried artwork notices."""


class BuddyCharacterCreateRequested(Message):
    """Review a saved Buddy or native archive as an independent character."""

    def __init__(self, *, archive: bool = False) -> None:
        self.archive = archive
        super().__init__()


class PersonaVisualBuddyManageRequested(Message):
    """Open existing Buddy management from one exact saved-pack inventory."""

    def __init__(
        self,
        browser: PersonasPersonaVisualPackWidget,
        inventory: PersonaVisualDraftInventory,
    ) -> None:
        """Capture the browser and immutable inventory that requested management.

        Args:
            browser: Mounted browser emitting this request.
            inventory: Saved inventory visible when the action was activated.
        """
        self.browser = browser
        self.inventory = inventory
        super().__init__()


class PersonaVisualSaveRequested(Message):
    """Ask the screen to publish its current isolated draft exactly once."""


class PersonaVisualCancelRequested(Message):
    """Ask the screen to cancel work and discard only its isolated draft."""


class PersonaVisualCustomStateDialog(
    SafeModalDismissMixin, ModalScreen[tuple[str, str, str] | None]
):
    """Collect one safe custom state key, visible label, and catalog kind."""

    SAFE_MODAL_CONTENT = "#persona-visual-custom-dialog"
    BINDINGS: ClassVar = [("escape", "request_safe_cancel", "Cancel")]

    BUNDLED_CSS = """
    PersonaVisualCustomStateDialog {
        align: center middle;
        background: $background 60%;
    }

    PersonaVisualCustomStateDialog #persona-visual-custom-dialog {
        width: 64;
        max-width: 92%;
        height: auto;
        padding: 1 2;
        border: round $ds-action-focus;
        background: $ds-surface-panel;
    }

    PersonaVisualCustomStateDialog #persona-visual-custom-error {
        height: auto;
        color: $ds-status-error-readable;
        margin-top: $ds-space-stack;
    }

    PersonaVisualCustomStateDialog .persona-visual-custom-actions {
        height: 3;
        margin-top: 1;
    }

    PersonaVisualCustomStateDialog Button {
        width: 1fr;
        min-width: 0;
    }
"""

    def compose(self) -> ComposeResult:
        with Vertical(id="persona-visual-custom-dialog"):
            yield Label("Custom state key")
            yield Input(placeholder="operator-ready", id="persona-visual-custom-key")
            yield Label("Visible label")
            yield Input(placeholder="Operator ready", id="persona-visual-custom-label")
            yield Label("Kind")
            yield Select(
                (
                    ("Mood", "mood"),
                    ("Reaction", "reaction"),
                    ("Live state variant", "live_variant"),
                    ("Tool activity variant", "tool_variant"),
                    ("MCP tool state", "mcp_runtime"),
                    ("Pack-private state", "pack_private"),
                ),
                value="mood",
                allow_blank=False,
                id="persona-visual-custom-kind",
            )
            yield Static("", id="persona-visual-custom-error", markup=False)
            with Horizontal(classes="persona-visual-custom-actions"):
                yield Button("Add State", id="persona-visual-custom-confirm")
                yield Button("Cancel", id="persona-visual-custom-dismiss")

    @on(Input.Changed, "#persona-visual-custom-key")
    @on(Input.Changed, "#persona-visual-custom-label")
    def _clear_validation_error(self) -> None:
        if self.is_mounted:
            self.query_one("#persona-visual-custom-error", Static).update("")

    @on(Button.Pressed, "#persona-visual-custom-confirm")
    def _confirm(self, event: Button.Pressed) -> None:
        event.stop()
        key_input = self.query_one("#persona-visual-custom-key", Input)
        label_input = self.query_one("#persona-visual-custom-label", Input)
        key = key_input.value.strip()
        label = label_input.value.strip()
        error = self.query_one("#persona-visual-custom-error", Static)
        if not key:
            error.update("Custom state key is required.")
            key_input.focus()
            return
        if key in RESERVED_STATES:
            error.update("Reserved state keys cannot be used as custom states.")
            key_input.focus()
            return
        if not label:
            error.update("Visible label is required.")
            label_input.focus()
            return
        error.update("")
        self.dismiss_safe_once(
            (
                key,
                label,
                str(self.query_one("#persona-visual-custom-kind", Select).value),
            )
        )

    @on(Button.Pressed, "#persona-visual-custom-dismiss")
    async def _cancel(self, event: Button.Pressed) -> None:
        event.stop()
        await self.request_safe_cancel(source="button")


PersonaVisualAvailability = Literal[
    "available", "loading", "server", "unavailable", "unsaved"
]
PersonaVisualBusyState = Literal["importing", "preparing", "previewing", "saving"]


class PersonasPersonaVisualPackWidget(Vertical):
    """Browse one path-free draft inventory and emit typed authoring actions."""

    BUNDLED_CSS = """
    PersonasPersonaVisualPackWidget {
        width: 100%;
        height: 33;
        min-height: 20;
        margin-top: 1;
        padding: 1;
        border: round $surface-lighten-1;
        background: $panel;
    }

    PersonasPersonaVisualPackWidget .persona-visual-copy {
        width: 100%;
        height: auto;
    }

    PersonasPersonaVisualPackWidget #personas-persona-visual-notice,
    PersonasPersonaVisualPackWidget #personas-persona-visual-status {
        color: $text-muted;
    }

    PersonasPersonaVisualPackWidget #personas-persona-visual-body {
        width: 100%;
        height: 1fr;
        min-height: 8;
        margin-top: 1;
    }

    PersonasPersonaVisualPackWidget #personas-persona-visual-results {
        width: 2fr;
        height: 100%;
        min-width: 20;
    }

    PersonasPersonaVisualPackWidget #personas-persona-visual-preview-host {
        width: 1fr;
        height: 100%;
        min-width: 18;
        margin-left: 1;
        padding: 1;
        background: $surface;
        content-align: center middle;
    }

    PersonasPersonaVisualPackWidget #personas-persona-visual-actions {
        width: 100%;
        height: 12;
        layout: grid;
        grid-size: 3 4;
        grid-gutter: 0 1;
        margin-top: 1;
    }

    PersonasPersonaVisualPackWidget #personas-persona-visual-actions Button {
        width: 1fr;
        height: 3;
        min-width: 0;
        border: none;
    }

    PersonasPersonaVisualPackWidget #personas-persona-visual-actions Button:focus {
        outline: heavy $ds-active-fg;
    }

    PersonasPersonaVisualPackWidget.-narrow {
        height: 37;
    }

    PersonasPersonaVisualPackWidget.-narrow #personas-persona-visual-body {
        height: 12;
    }

    PersonasPersonaVisualPackWidget.-narrow #personas-persona-visual-preview-host {
        min-width: 14;
        padding: 0 1;
    }"""

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("id", "personas-persona-visual-pack")
        super().__init__(**kwargs)
        self._availability: PersonaVisualAvailability = "unsaved"
        self._busy: PersonaVisualBusyState | None = None
        self._inventory: PersonaVisualDraftInventory | None = None
        self._rows: tuple[PersonaVisualDraftRow, ...] = ()
        self._selected: PersonaVisualDraftRow | None = None
        self._dirty = False
        self._preview_content: Widget | None = None
        # Task 11: review-only carried-policy line (see show_policy_rule_notice).
        self._policy_rule_notice: str = ""

    def compose(self) -> ComposeResult:
        yield Static(
            "Buddy Operational States",
            id="personas-persona-visual-title",
            classes="persona-visual-copy",
        )
        yield Static(
            "Save Persona first to author a visual pack.",
            id="personas-persona-visual-notice",
            classes="persona-visual-copy",
            markup=False,
        )
        yield Static(
            "No draft loaded",
            id="personas-persona-visual-status",
            classes="persona-visual-copy",
            markup=False,
        )
        with Horizontal(id="personas-persona-visual-body"):
            yield OptionList(id="personas-persona-visual-results")
            with Container(id="personas-persona-visual-preview-host"):
                yield Static(
                    "Select a state to preview.",
                    id="personas-persona-visual-preview",
                    markup=False,
                )
        with Horizontal(id="personas-persona-visual-actions"):
            yield Button(
                "Replace…",
                id="personas-persona-visual-replace",
                classes="console-action-secondary",
            )
            yield Button(
                "Clear",
                id="personas-persona-visual-clear",
                classes="console-action-subdued",
            )
            yield Button(
                "Add Custom State",
                id="personas-persona-visual-add-custom",
                classes="console-action-secondary",
            )
            yield Button(
                "Import Pack…",
                id="personas-persona-visual-import",
                classes="console-action-secondary",
            )
            yield Button(
                "Save Pack",
                id="personas-persona-visual-save",
                classes="console-action-primary",
            )
            yield Button(
                "Cancel Draft",
                id="personas-persona-visual-cancel",
                classes="console-action-subdued",
            )

            yield Button(
                "Manage Buddy…",
                id="personas-persona-visual-buddy",
                classes="console-action-secondary",
                tooltip="Open Buddy management. Artwork changes require Apply.",
            )
            yield Button(
                "Create character…",
                id="personas-persona-visual-create-character",
                classes="console-action-secondary",
                tooltip="Create an independent character from this saved Buddy.",
            )
            yield Button(
                "From Buddy archive…",
                id="personas-persona-visual-character-archive",
                classes="console-action-secondary",
            )

            yield Button(
                "Petdex…",
                id="personas-persona-visual-petdex",
                classes="console-action-secondary",
            )
            yield Button(
                "Export saved pack…",
                id="personas-persona-visual-export",
                classes="console-action-secondary",
            )

    def on_mount(self) -> None:
        if self.parent is not None and bool(
            self.parent.query("#personas-editor-persona-visual-title")
        ):
            self.query_one("#personas-persona-visual-title", Static).display = False
        self._sync_narrow()
        self._sync_copy_and_controls()

    def on_resize(self, event: events.Resize) -> None:
        self._sync_narrow(event.size.width)

    def _sync_narrow(self, width: int | None = None) -> None:
        width = self.size.width if width is None else width
        self.set_class(width < 96, "-narrow")

    @property
    def selected_state(self) -> str | None:
        """Return the selected path-free state key."""

        return self._selected.state if self._selected is not None else None

    @property
    def availability(self) -> PersonaVisualAvailability:
        """Return the current local/server authoring availability."""

        return self._availability

    @property
    def saved_inventory(self) -> PersonaVisualDraftInventory | None:
        """Return the saved inventory currently eligible to open management.

        Returns:
            Current complete local inventory while idle and clean, else None.
        """
        if (
            self._availability == "available"
            and self._busy is None
            and not self._dirty
            and self._inventory is not None
            and self._inventory.activatable
        ):
            return self._inventory
        return None

    def set_availability(self, availability: PersonaVisualAvailability) -> None:
        """Show one honest authoring eligibility state."""

        if availability not in {
            "available",
            "loading",
            "server",
            "unavailable",
            "unsaved",
        }:
            raise ValueError("persona_visual_availability_invalid")
        self._availability = availability
        if availability != "available":
            self._inventory = None
            self._rows = ()
            self._selected = None
            self._dirty = False
            self._busy = None
            if self.is_mounted:
                self.query_one(
                    "#personas-persona-visual-results", OptionList
                ).clear_options()
                self._replace_preview("Select a state to preview.")
        if self.is_mounted:
            self._sync_copy_and_controls()

    def show_inventory(
        self,
        inventory: PersonaVisualDraftInventory,
        *,
        dirty: bool,
    ) -> None:
        """Render one path-free draft inventory without loading image bytes."""

        if (
            type(inventory) is not PersonaVisualDraftInventory
            or type(dirty) is not bool
        ):
            raise ValueError("persona_visual_inventory_invalid")
        self._availability = "available"
        self._inventory = inventory
        self._rows = inventory.rows
        self._dirty = dirty
        self._busy = None
        options = self.query_one("#personas-persona-visual-results", OptionList)
        options.clear_options()
        options.add_options(
            Option(
                Text(f"{row.label}  {'configured' if row.configured else 'empty'}"),
                id=f"state-{index}",
            )
            for index, row in enumerate(self._rows)
        )
        if self._rows:
            options.highlighted = 0
            self._select_index(0)
        else:
            self._selected = None
            self._replace_preview("No states available.")
        self._sync_copy_and_controls()

    def set_busy(self, busy: PersonaVisualBusyState | None) -> None:
        """Expose distinct cancellable preparation and atomic Save states."""

        if busy not in {None, "importing", "preparing", "previewing", "saving"}:
            raise ValueError("persona_visual_busy_state_invalid")
        self._busy = busy
        self._sync_copy_and_controls()

    def show_policy_rule_notice(self, count: int) -> None:
        """Surface the imported pack's carried policy-rule count (Task 11).

        The carried rules are narrowing-only review metadata — they are
        never applied by import; this line just makes them visible before
        publishing. ``count`` <= 0 clears the line.
        """
        safe_count = max(0, int(count or 0))
        self._policy_rule_notice = (
            f"Carries {safe_count} narrowing-only tool policy rule(s) "
            "— review before publishing."
            if safe_count
            else ""
        )
        if self.is_mounted:
            self._sync_copy_and_controls()

    def set_preview(self, renderable: object, *, state: str) -> Widget | None:
        """Mount a decoded selected preview and return its weak-targetable widget."""

        if self.selected_state != state:
            return None
        return self._replace_preview(renderable)

    def set_preview_unavailable(self, *, state: str) -> Widget | None:
        """Show a fixed failure only while the failed state remains selected."""

        if self.selected_state != state:
            return None
        return self._replace_preview("Preview unavailable.")

    def _replace_preview(self, renderable: object) -> Widget:
        host = self.query_one("#personas-persona-visual-preview-host", Container)
        status = self.query_one("#personas-persona-visual-preview", Static)
        if self._preview_content is not None:
            self._preview_content.remove()
            self._preview_content = None
        if not isinstance(renderable, Widget):
            status.display = True
            status.update(renderable)
            return status
        status.display = False
        self._preview_content = renderable
        host.mount(renderable)
        return renderable

    def _select_index(self, index: int) -> None:
        if not 0 <= index < len(self._rows):
            return
        row = self._rows[index]
        changed = row != self._selected
        self._selected = row
        if changed:
            self._replace_preview("Loading selected preview…")
            self.post_message(PersonaVisualPreviewRequested(row.state))
        self._sync_copy_and_controls()

    def _sync_copy_and_controls(self) -> None:
        if not self.is_mounted:
            return
        notice = {
            "available": "Local Persona — active visuals stay unchanged until Save Pack.",
            "loading": "Loading Persona Visual draft…",
            "server": "Save Local Copy first to author a Persona Visual pack.",
            "unavailable": "Persona Visual is unavailable for this Persona.",
            "unsaved": "Save Persona first to author a visual pack.",
        }[self._availability]
        if self._policy_rule_notice:
            notice = f"{notice}\n{self._policy_rule_notice}"
        self.query_one("#personas-persona-visual-notice", Static).update(notice)
        status = self._status_copy()
        self.query_one("#personas-persona-visual-status", Static).update(status)
        available = self._availability == "available"
        selected = self._selected is not None
        idle = self._busy is None
        unavailable_tip = {
            "loading": "Loading Persona Visual draft…",
            "server": "Save Local Copy first to author a visual pack.",
            "unavailable": "Persona Visual is unavailable for this Persona.",
            "unsaved": "Save Persona first to author a visual pack.",
        }.get(self._availability)
        busy_tip = "Wait for the current visual pack operation to finish."
        incomplete_tip = (
            "Configure all required states (idle, listening, thinking, speaking, error) first."
        )
        dirty_tip = "Save Pack or Cancel Draft first."

        replace_btn = self.query_one("#personas-persona-visual-replace", Button)
        replace_btn.disabled = not (available and selected and idle)
        replace_btn.tooltip = (
            unavailable_tip
            if not available
            else (
                busy_tip
                if not idle
                else ("Select a state first." if not selected else None)
            )
        )

        clear_btn = self.query_one("#personas-persona-visual-clear", Button)
        clear_btn.disabled = not (available and selected and idle)
        clear_btn.tooltip = (
            unavailable_tip
            if not available
            else (
                busy_tip
                if not idle
                else ("Select a state first." if not selected else None)
            )
        )

        for action in ("add-custom", "import"):
            btn = self.query_one(f"#personas-persona-visual-{action}", Button)
            btn.disabled = not (available and idle)
            btn.tooltip = (
                unavailable_tip if not available else (busy_tip if not idle else None)
            )

        activatable = self._inventory is not None and self._inventory.activatable
        save_btn = self.query_one("#personas-persona-visual-save", Button)
        save_btn.disabled = not (available and idle and self._dirty and activatable)
        if not available:
            save_btn.tooltip = unavailable_tip
        elif not idle:
            save_btn.tooltip = busy_tip
        elif not self._dirty:
            save_btn.tooltip = "No unsaved visual pack changes to save."
        elif not activatable:
            save_btn.tooltip = incomplete_tip
        else:
            save_btn.tooltip = None

        buddy_btn = self.query_one("#personas-persona-visual-buddy", Button)
        buddy_btn.disabled = self.saved_inventory is None
        if not buddy_btn.disabled:
            buddy_btn.tooltip = "Open Buddy management. Artwork changes require Apply."
        elif not available:
            buddy_btn.tooltip = unavailable_tip
        elif not idle:
            buddy_btn.tooltip = busy_tip
        elif self._dirty:
            buddy_btn.tooltip = dirty_tip
        else:
            buddy_btn.tooltip = incomplete_tip

        create_char_btn = self.query_one(
            "#personas-persona-visual-create-character", Button
        )
        create_char_btn.disabled = not (
            available and idle and not self._dirty and activatable
        )
        if not create_char_btn.disabled:
            create_char_btn.tooltip = (
                "Create an independent character from this saved Buddy."
            )
        elif not available:
            create_char_btn.tooltip = unavailable_tip
        elif not idle:
            create_char_btn.tooltip = busy_tip
        elif self._dirty:
            create_char_btn.tooltip = dirty_tip
        else:
            create_char_btn.tooltip = incomplete_tip

        archive_btn = self.query_one(
            "#personas-persona-visual-character-archive", Button
        )
        archive_btn.disabled = not (available and idle)
        archive_btn.tooltip = (
            unavailable_tip if not available else (busy_tip if not idle else None)
        )

        petdex_btn = self.query_one("#personas-persona-visual-petdex", Button)
        petdex_btn.disabled = not (available and idle and not self._dirty)
        if not available:
            petdex_btn.tooltip = unavailable_tip
        elif not idle:
            petdex_btn.tooltip = busy_tip
        elif self._dirty:
            petdex_btn.tooltip = dirty_tip
        else:
            petdex_btn.tooltip = None

        export_btn = self.query_one("#personas-persona-visual-export", Button)
        export_btn.disabled = not (
            available and idle and not self._dirty and activatable
        )
        if not available:
            export_btn.tooltip = unavailable_tip
        elif not idle:
            export_btn.tooltip = busy_tip
        elif self._dirty:
            export_btn.tooltip = dirty_tip
        elif not activatable:
            export_btn.tooltip = incomplete_tip
        else:
            export_btn.tooltip = None

        cancel_allowed = available and (
            self._dirty or self._busy in {"importing", "preparing", "previewing"}
        )
        cancel_btn = self.query_one("#personas-persona-visual-cancel", Button)
        cancel_btn.disabled = not (cancel_allowed and self._busy != "saving")
        if self._busy == "saving":
            cancel_btn.tooltip = "Publication cannot be cancelled while saving."
        elif not available:
            cancel_btn.tooltip = unavailable_tip
        elif not cancel_allowed:
            cancel_btn.tooltip = "No draft changes or active preparation to cancel."
        else:
            cancel_btn.tooltip = None

    def _missing_required_states(self) -> tuple[str, ...]:
        if self._inventory is None:
            return ()
        configured = {row.state for row in self._inventory.rows if row.configured}
        return tuple(state for state in REQUIRED_STATES if state not in configured)

    def _status_copy(self) -> str:
        if self._busy is not None:
            return {
                "importing": "Importing pack for review… Cancel Draft is available.",
                "preparing": "Preparing draft… Cancel Draft is available.",
                "previewing": "Loading selected preview… Cancel Draft is available.",
                "saving": "Saving pack… publication cannot be cancelled.",
            }[self._busy]
        if self._availability != "available" or self._inventory is None:
            return "No draft loaded"
        if self._dirty:
            if not self._inventory.activatable:
                missing = self._missing_required_states()
                if missing:
                    return (
                        "Draft — unsaved changes • missing required states: "
                        + ", ".join(missing)
                    )
            return "Draft — unsaved changes"
        if self._inventory.activatable:
            readiness = "complete"
        else:
            missing = self._missing_required_states()
            readiness = (
                f"incomplete (missing required: {', '.join(missing)})"
                if missing
                else "incomplete"
            )
        suffix = "asset" if self._inventory.asset_count == 1 else "assets"
        return f"Ready — {self._inventory.asset_count} {suffix} • {readiness}"

    @on(OptionList.OptionHighlighted, "#personas-persona-visual-results")
    def _option_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        if event.option_index is not None:
            self._select_index(event.option_index)

    def _post_selected(self, message_type: type[_PersonaVisualStateRequested]) -> None:
        if self._selected is not None:
            self.post_message(message_type(self._selected.state))

    @on(Button.Pressed, "#personas-persona-visual-replace")
    def _replace_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self._post_selected(PersonaVisualReplaceRequested)

    @on(Button.Pressed, "#personas-persona-visual-clear")
    def _clear_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self._post_selected(PersonaVisualClearRequested)

    @on(Button.Pressed, "#personas-persona-visual-add-custom")
    def _add_custom_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.post_message(PersonaVisualAddCustomRequested())

    @on(Button.Pressed, "#personas-persona-visual-import")
    def _import_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.post_message(PersonaVisualImportRequested())

    @on(Button.Pressed, "#personas-persona-visual-petdex")
    def _petdex_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.post_message(PetdexImportRequested())

    @on(Button.Pressed, "#personas-persona-visual-export")
    def _export_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.post_message(PersonaVisualExportRequested())

    @on(Button.Pressed, "#personas-persona-visual-buddy")
    def _manage_buddy(self, event: Button.Pressed) -> None:
        event.stop()
        inventory = self.saved_inventory
        if inventory is not None:
            self.post_message(PersonaVisualBuddyManageRequested(self, inventory))

    @on(Button.Pressed, "#personas-persona-visual-create-character")
    def _create_character_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.post_message(BuddyCharacterCreateRequested())

    @on(Button.Pressed, "#personas-persona-visual-character-archive")
    def _character_archive_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.post_message(BuddyCharacterCreateRequested(archive=True))

    @on(Button.Pressed, "#personas-persona-visual-save")
    def _save_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.post_message(PersonaVisualSaveRequested())

    @on(Button.Pressed, "#personas-persona-visual-cancel")
    def _cancel_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.post_message(PersonaVisualCancelRequested())


__all__ = [
    "BuddyCharacterCreateRequested",
    "PersonaVisualAddCustomRequested",
    "PersonaVisualBuddyManageRequested",
    "PersonaVisualCancelRequested",
    "PersonaVisualClearRequested",
    "PersonaVisualCustomStateDialog",
    "PersonaVisualExportRequested",
    "PersonaVisualImportRequested",
    "PersonaVisualPreviewRequested",
    "PersonaVisualReplaceRequested",
    "PersonaVisualSaveRequested",
    "PersonasPersonaVisualPackWidget",
    "PetdexImportRequested",
]
