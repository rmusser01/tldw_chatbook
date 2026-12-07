"""Center detail widget for the Roleplay Lore/world-book mode (Entries + Settings)."""

from __future__ import annotations

from typing import Any

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.widgets import (
    Button,
    DataTable,
    Input,
    Label,
    Select,
    Static,
    Switch,
    TabbedContent,
    TabPane,
    TextArea,
)

from tldw_chatbook.Character_Chat.world_info_regex import validate_regex_pattern

POSITIONS = (
    ("before_char", "Before message (inner)"),
    ("after_char", "After message (inner)"),
    ("at_start", "Message top (outer)"),
    ("at_end", "Message bottom (outer)"),
)
POSITION_LABELS: dict[str, str] = dict(POSITIONS)


class LoreSettingsEdited(Message):
    """The lore settings dirty state transitioned (either direction)."""

    def __init__(self, is_dirty: bool) -> None:
        super().__init__()
        self.is_dirty = is_dirty


class LoreBookEnableToggled(Message):
    def __init__(self, enabled: bool) -> None:
        super().__init__()
        self.enabled = enabled


class LoreEntryAddRequested(Message):
    def __init__(self, payload: dict) -> None:
        super().__init__()
        self.payload = payload


class LoreEntryUpdateRequested(Message):
    def __init__(self, entry_id: str, payload: dict) -> None:
        super().__init__()
        self.entry_id = entry_id
        self.payload = payload


class LoreEntryDeleteRequested(Message):
    def __init__(self, entry_id: str) -> None:
        super().__init__()
        self.entry_id = entry_id


class LoreEntriesReorderRequested(Message):
    def __init__(self, entry_ids: list[str]) -> None:
        super().__init__()
        self.entry_ids = entry_ids


class LoreBookSettingsSaveRequested(Message):
    def __init__(
        self, payload: dict, *, submitted_snapshot: tuple | None = None
    ) -> None:
        super().__init__()
        self.payload = payload
        self.submitted_snapshot = submitted_snapshot


class LoreBookExportRequested(Message):
    """Intent: export the currently selected world book to a file (JSON)."""


class LoreAttachRequested(Message):
    """Intent: attach the selected world book to a conversation (opens a picker)."""


class LoreDetachRequested(Message):
    """Intent: detach the selected world book from a conversation."""

    def __init__(self, conversation_id: str) -> None:
        super().__init__()
        self.conversation_id = conversation_id


class PersonasLoreDetailWidget(Vertical):
    """Entries + Settings tabs for one lore/world book. Emits intents; owns no I/O."""

    BUNDLED_CSS = """
    PersonasLoreDetailWidget {
        height: 1fr;
        min-height: 0;
    }
    PersonasLoreDetailWidget #personas-lore-world-info-disabled {
        height: auto;
        color: $ds-status-warning-readable;
        padding: 0 1;
    }
    PersonasLoreDetailWidget #personas-lore-entries-scroll,
    PersonasLoreDetailWidget #personas-lore-settings-scroll {
        height: 1fr;
    }
    PersonasLoreDetailWidget #personas-lore-entries-table {
        min-height: 6;
        max-height: 12;
    }
    PersonasLoreDetailWidget .personas-lore-form-row {
        height: auto;
    }
    PersonasLoreDetailWidget .personas-lore-field-label {
        width: auto;
        height: 1;
        color: $ds-text-muted;
    }
    PersonasLoreDetailWidget #personas-lore-entry-error {
        width: 1fr;
        height: auto;
        color: $ds-status-error-readable;
        padding-left: 1;
    }
    PersonasLoreDetailWidget #personas-lore-entry-content,
    PersonasLoreDetailWidget #personas-lore-description {
        height: 4;
    }
    PersonasLoreDetailWidget #personas-lore-status {
        height: 1;
    }
    PersonasLoreDetailWidget #personas-lore-attachments-table {
        height: auto;
        max-height: 8;
    }
    PersonasLoreDetailWidget .personas-work-form-row {
        height: $ds-height-auto;
        align-vertical: middle;
    }
    PersonasLoreDetailWidget .personas-work-form-label {
        width: $ds-width-auto;
        margin-right: $ds-space-1;
    }
    PersonasLoreDetailWidget .personas-work-form-control {
        width: $ds-width-fill;
        min-width: $ds-size-5;
        margin-right: $ds-space-1;
    }
    PersonasLoreDetailWidget .personas-work-form-switch {
        width: $ds-width-auto;
        height: $ds-size-1;
        border: none;
        padding: $ds-space-0;
        margin-right: $ds-space-1;
    }
    PersonasLoreDetailWidget .personas-work-form-btn {
        width: $ds-width-auto;
        min-width: $ds-size-0;
        padding: $ds-space-0 $ds-space-1;
        margin-right: $ds-space-1;
    }
    PersonasLoreDetailWidget .personas-work-field-label {
        width: $ds-width-auto;
        height: $ds-size-1;
        color: $ds-text-muted;
    }
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._entries: list[dict] = []
        self._attachment_rows: list[dict] = []
        self._suppress_enabled_toggle: bool = (
            False  # True while we set the Switch programmatically
        )
        # settings_snapshot() as loaded or last saved; None while no book is
        # loaded (TASK-33910.48 interim, read only by the import landing).
        self._loaded_settings: tuple | None = None
        self._last_dirty_sent: bool = False
        self._loaded_entry_snapshot: dict | None = None
        self._loaded_entry_id: str | None = None

    # ----- compose -----

    def compose(self) -> ComposeResult:
        """Build the Entries and Settings tab panes.

        Returns:
            ComposeResult: The child widgets that make up this container
            (the tabbed Entries/Settings layout plus the status line).
        """
        banner = Static(
            "World info is disabled in config ([character_chat] enable_world_info = false). Lore books will not inject in Console.",
            id="personas-lore-world-info-disabled",
            markup=False,
        )
        banner.display = False
        yield banner
        with TabbedContent(id="personas-lore-tabs"):
            with TabPane("Entries", id="personas-lore-tab-entries"):
                with VerticalScroll(id="personas-lore-entries-scroll"):
                    yield DataTable(id="personas-lore-entries-table", cursor_type="row")
                    with Horizontal(classes="personas-lore-form-row personas-work-form-row"):
                        yield Static(
                            "Keys",
                            id="personas-lore-entry-keys-label",
                            classes="personas-lore-field-label personas-work-form-label",
                            markup=False,
                        )
                        yield Input(
                            placeholder="Keys (comma-separated)",
                            id="personas-lore-entry-keys",
                            classes="personas-work-form-control",
                        )
                    with Horizontal(classes="personas-lore-form-row personas-work-form-row"):
                        yield Static(
                            "Position",
                            id="personas-lore-entry-position-label",
                            classes="personas-work-form-label",
                            markup=False,
                        )
                        yield Select(
                            [(label, value) for value, label in POSITIONS],
                            id="personas-lore-entry-position",
                            value="before_char",
                            allow_blank=False,
                            classes="personas-work-form-control",
                        )
                        yield Static(
                            "Pri",
                            id="personas-lore-entry-priority-label",
                            classes="personas-work-form-label",
                            markup=False,
                        )
                        yield Input(
                            placeholder="0–100",
                            id="personas-lore-entry-priority",
                            value="0",
                            classes="personas-work-form-control",
                        )
                    with Horizontal(classes="personas-lore-form-row personas-work-form-row"):
                        yield Static(
                            "Enabled",
                            classes="personas-work-form-label",
                            markup=False,
                        )
                        yield Switch(
                            value=True,
                            id="personas-lore-entry-enabled",
                            classes="personas-work-form-switch",
                            tooltip="Entry enabled",
                        )
                        yield Static(
                            "Selective",
                            classes="personas-work-form-label",
                            markup=False,
                        )
                        yield Switch(
                            value=False,
                            id="personas-lore-entry-selective",
                            classes="personas-work-form-switch",
                        )
                    with Horizontal(classes="personas-lore-form-row personas-work-form-row"):
                        yield Static(
                            "Case-sensitive",
                            classes="personas-work-form-label",
                            markup=False,
                        )
                        yield Switch(
                            value=False,
                            id="personas-lore-entry-case-sensitive",
                            classes="personas-work-form-switch",
                        )
                        yield Static(
                            "Regex",
                            classes="personas-work-form-label",
                            markup=False,
                        )
                        yield Switch(
                            value=False,
                            id="personas-lore-entry-regex",
                            classes="personas-work-form-switch",
                        )
                    with Horizontal(classes="personas-lore-form-row personas-work-form-row"):
                        yield Static(
                            "Secondary keys",
                            id="personas-lore-entry-secondary-keys-label",
                            classes="personas-lore-field-label personas-work-form-label",
                            markup=False,
                        )
                        yield Input(
                            placeholder="Secondary keys (comma-separated)",
                            id="personas-lore-entry-secondary-keys",
                            classes="personas-work-form-control",
                            tooltip="Enable Selective to require secondary keys.",
                        )
                    with Horizontal(classes="personas-lore-form-row personas-work-form-row"):
                        yield Static(
                            "Content",
                            id="personas-lore-entry-content-label",
                            classes="personas-lore-field-label personas-work-field-label",
                            markup=False,
                        )
                        yield Static("", id="personas-lore-entry-error", markup=False)
                    yield TextArea(id="personas-lore-entry-content")
                    with Horizontal(classes="personas-lore-form-row personas-work-form-row"):
                        yield Button(
                            "Add",
                            id="personas-lore-entry-add",
                            classes="console-action-secondary personas-work-form-btn",
                        )
                        yield Button(
                            "Update",
                            id="personas-lore-entry-update",
                            classes="console-action-secondary personas-work-form-btn",
                            disabled=True,
                            tooltip="Select an entry row first.",
                        )
                        yield Button(
                            "Delete",
                            id="personas-lore-entry-delete",
                            classes="console-action-secondary personas-destructive personas-work-form-btn",
                            disabled=True,
                            tooltip="Select an entry row first.",
                        )
                        yield Button(
                            "Move up",
                            id="personas-lore-entry-move-up",
                            classes="console-action-secondary personas-work-form-btn",
                            disabled=True,
                            tooltip="Select an entry row first.",
                        )
                        yield Button(
                            "Move down",
                            id="personas-lore-entry-move-down",
                            classes="console-action-secondary personas-work-form-btn",
                            disabled=True,
                            tooltip="Select an entry row first.",
                        )
            with TabPane("Settings", id="personas-lore-tab-settings"):
                with VerticalScroll(id="personas-lore-settings-scroll"):
                    yield Static(
                        "Name",
                        id="personas-lore-name-label",
                        classes="personas-lore-field-label personas-work-field-label",
                        markup=False,
                    )
                    yield Input(placeholder="Name", id="personas-lore-name")
                    yield Static(
                        "Description",
                        id="personas-lore-description-label",
                        classes="personas-lore-field-label personas-work-field-label",
                        markup=False,
                    )
                    yield TextArea(id="personas-lore-description")
                    yield Static(
                        "Scan depth",
                        id="personas-lore-scan-depth-label",
                        classes="personas-lore-field-label personas-work-field-label",
                        markup=False,
                    )
                    yield Input(
                        placeholder="Scan depth",
                        id="personas-lore-scan-depth",
                        value="3",
                    )
                    yield Static(
                        "Token budget",
                        id="personas-lore-token-budget-label",
                        classes="personas-lore-field-label personas-work-field-label",
                        markup=False,
                    )
                    yield Input(
                        placeholder="Token budget",
                        id="personas-lore-token-budget",
                        value="500",
                    )
                    with Horizontal(classes="personas-lore-form-row personas-work-form-row"):
                        yield Static(
                            "Recursive scanning",
                            classes="personas-work-form-label",
                            markup=False,
                        )
                        yield Switch(
                            value=False,
                            id="personas-lore-recursive",
                            classes="personas-work-form-switch",
                        )
                    with Horizontal(classes="personas-lore-form-row personas-work-form-row"):
                        yield Static(
                            "Enabled",
                            classes="personas-work-form-label",
                            markup=False,
                        )
                        yield Switch(
                            value=True,
                            id="personas-lore-enabled",
                            classes="personas-work-form-switch",
                        )
                        yield Static(
                            "Saves immediately",
                            id="personas-lore-enabled-note",
                            markup=False,
                            classes="destination-purpose personas-work-form-label",
                        )
                    with Horizontal(classes="personas-lore-form-row personas-work-form-row"):
                        yield Button(
                            "Save settings",
                            id="personas-lore-settings-save",
                            classes="console-action-primary personas-work-form-btn",
                        )
                        yield Button(
                            "Discard",
                            id="personas-lore-settings-discard",
                            classes="console-action-secondary personas-work-form-btn",
                            disabled=True,
                            tooltip="No unsaved settings changes to discard.",
                        )
                        yield Button(
                            "Export",
                            id="personas-lore-export",
                            classes="console-action-secondary personas-work-form-btn",
                        )
            with TabPane("Attachments", id="personas-lore-tab-attachments"):
                yield Static(
                    "Not attached to any conversation yet.",
                    id="personas-lore-attachments-empty",
                    markup=False,
                )
                yield DataTable(id="personas-lore-attachments-table", cursor_type="row")
                with Horizontal(classes="personas-lore-form-row personas-work-form-row"):
                    yield Button(
                        "Attach to conversation…",
                        id="personas-lore-attach-add",
                        classes="console-action-secondary personas-work-form-btn",
                    )
                    yield Button(
                        "Detach",
                        id="personas-lore-attach-detach",
                        classes="console-action-secondary personas-work-form-btn",
                        disabled=True,
                        tooltip="Select an attached conversation first.",
                    )
        yield Static("", id="personas-lore-status", markup=False)

    def on_mount(self) -> None:
        """Register the entries table's columns once the widget is mounted.

        Returns:
            None.
        """
        if not self.is_attached:
            return
        table = self.query_one("#personas-lore-entries-table", DataTable)
        table.add_columns("Keys", "Content", "Position", "Priority", "Enabled")
        self.query_one("#personas-lore-attachments-table", DataTable).add_columns(
            "Conversation", "ID"
        )
        self._sync_secondary_keys_disabled()
        self._loaded_entry_snapshot = self._entry_form_snapshot()
        self._sync_entry_action_buttons()
        self._sync_attachment_action_buttons()
        self._sync_discard_button()
        self.refresh_world_info_config_banner()

    def refresh_world_info_config_banner(self) -> None:
        """Show a warning banner when world info is globally disabled in config."""
        try:
            from tldw_chatbook.config import get_cli_setting

            enabled = bool(get_cli_setting("character_chat", "enable_world_info", True))
        except Exception:
            enabled = True
        self.query_one("#personas-lore-world-info-disabled", Static).display = (
            not enabled
        )

    def _sync_secondary_keys_disabled(self) -> None:
        """Grey the secondary-keys input when Selective is off (pure visual hint;
        the stored value is preserved either way).

        Called from on_mount, from _fill_form_from_entry (Textual does NOT fire
        Switch.Changed when a switch is set to the value it already holds — the
        same hazard _set_enabled_switch guards against), and from the Selective
        switch's Changed handler.
        """
        selective = self.query_one("#personas-lore-entry-selective", Switch).value
        sec = self.query_one("#personas-lore-entry-secondary-keys", Input)
        sec.disabled = not selective
        sec.tooltip = (
            "Comma-separated secondary keys required when Selective is enabled."
            if selective
            else "Enable Selective to require secondary keys."
        )

    def _sync_entry_action_buttons(self) -> None:
        has_selection = self.selected_entry_id is not None
        for button_id, enabled_tip in (
            ("#personas-lore-entry-update", "Update the selected entry."),
            ("#personas-lore-entry-delete", "Delete the selected entry."),
            ("#personas-lore-entry-move-up", "Move the selected entry up."),
            ("#personas-lore-entry-move-down", "Move the selected entry down."),
        ):
            btn = self.query_one(button_id, Button)
            btn.disabled = not has_selection
            btn.tooltip = enabled_tip if has_selection else "Select an entry row first."

    def _sync_attachment_action_buttons(self) -> None:
        has_selection = self._selected_attachment_id() is not None
        btn = self.query_one("#personas-lore-attach-detach", Button)
        btn.disabled = not has_selection
        btn.tooltip = (
            "Detach from the selected conversation."
            if has_selection
            else "Select an attached conversation first."
        )

    def _sync_discard_button(self) -> None:
        dirty = self.has_unsaved_settings
        btn = self.query_one("#personas-lore-settings-discard", Button)
        btn.disabled = not dirty
        btn.tooltip = (
            "Discard unsaved settings changes."
            if dirty
            else "No unsaved settings changes to discard."
        )

    def _entry_form_snapshot(self) -> dict:
        """Capture raw entry-form controls for dirty tracking."""
        return {
            "keys": self.query_one("#personas-lore-entry-keys", Input).value,
            "content": self.query_one("#personas-lore-entry-content", TextArea).text,
            "position": str(self.query_one("#personas-lore-entry-position", Select).value),
            "priority": self.query_one("#personas-lore-entry-priority", Input).value,
            "enabled": bool(self.query_one("#personas-lore-entry-enabled", Switch).value),
            "case_sensitive": bool(
                self.query_one("#personas-lore-entry-case-sensitive", Switch).value
            ),
            "selective": bool(
                self.query_one("#personas-lore-entry-selective", Switch).value
            ),
            "regex": bool(self.query_one("#personas-lore-entry-regex", Switch).value),
            "secondary_keys": self.query_one(
                "#personas-lore-entry-secondary-keys", Input
            ).value,
        }

    def clear_entry_form(self) -> None:
        """Reset all entry-form controls and clear entry dirty state."""
        self.query_one("#personas-lore-entry-keys", Input).value = ""
        self.query_one("#personas-lore-entry-content", TextArea).text = ""
        self.query_one("#personas-lore-entry-position", Select).value = "before_char"
        self.query_one("#personas-lore-entry-priority", Input).value = "0"
        self.query_one("#personas-lore-entry-enabled", Switch).value = True
        self.query_one("#personas-lore-entry-case-sensitive", Switch).value = False
        self.query_one("#personas-lore-entry-selective", Switch).value = False
        self.query_one("#personas-lore-entry-regex", Switch).value = False
        self.query_one("#personas-lore-entry-secondary-keys", Input).value = ""
        self.query_one("#personas-lore-entry-error", Static).update("")
        self._sync_secondary_keys_disabled()
        self._loaded_entry_id = None
        self._loaded_entry_snapshot = self._entry_form_snapshot()

    def has_unsaved_entry_edits(self) -> bool:
        """Return whether the entry form has unsubmitted edits."""
        if self._loaded_entry_snapshot is None:
            return False
        return self._entry_form_snapshot() != self._loaded_entry_snapshot

    # ----- public API -----

    def load_book(self, record: dict) -> None:
        """Fill settings + entries from a get_world_book()/summary dict.

        Args:
            record: A normalized world-book dict with name/description/
                scan_depth/token_budget/recursive_scanning/enabled and
                optionally entries.

        Returns:
            None.
        """
        self.clear_entry_form()
        self.query_one("#personas-lore-name", Input).value = str(
            record.get("name") or ""
        )
        self.query_one("#personas-lore-description", TextArea).text = str(
            record.get("description") or ""
        )
        self.query_one("#personas-lore-scan-depth", Input).value = str(
            record.get("scan_depth") or 3
        )
        self.query_one("#personas-lore-token-budget", Input).value = str(
            record.get("token_budget") or 500
        )
        self.query_one("#personas-lore-recursive", Switch).value = bool(
            record.get("recursive_scanning", False)
        )
        self._set_enabled_switch(bool(record.get("enabled", True)))
        self.update_entries(list(record.get("entries") or []))
        self.query_one("#personas-lore-status", Static).update("")
        self._loaded_settings = self.settings_snapshot()
        self._last_dirty_sent = False
        self._sync_discard_button()
        self.refresh_world_info_config_banner()

    def update_entries(self, entries: list[dict]) -> None:
        """Re-render the entries table from a fresh service response.

        Args:
            entries: Normalized entry dicts (as returned by the world-book
                service) to display, in application order.
        """
        self._entries = list(entries)
        table = self.query_one("#personas-lore-entries-table", DataTable)
        table.clear()
        for entry in self._entries:
            enabled = bool(entry.get("enabled", True))
            style = "dim" if not enabled else ""
            keys = ", ".join(str(k) for k in (entry.get("keys") or []))
            content = str(entry.get("content") or "")
            preview = content if len(content) <= 60 else content[:57] + "..."
            raw_pos = str(entry.get("position") or "before_char")
            pos_label = POSITION_LABELS.get(raw_pos, raw_pos)
            # Cells are rich.text.Text objects (NOT markup) — DataTable renders
            # them verbatim, so raw user text is already safe. Do NOT rich-escape
            # here: escaping ahead of a plain Text() injects literal backslashes
            # for bracket-tag-like text (e.g. "[note]" -> "\[note]").
            table.add_row(
                Text(keys, style=style),
                Text(preview, style=style),
                Text(pos_label, style=style),
                Text(str(entry.get("priority") or 0), style=style),
                Text("yes" if enabled else "no", style=style),
                key=str(entry.get("id")),
            )
        if not self._entries:
            self.clear_entry_form()
        else:
            self._loaded_entry_id = None
            self.query_one("#personas-lore-entry-error", Static).update("")
        self._sync_entry_action_buttons()

    def load_attachments(self, rows: list[dict]) -> None:
        """Render the conversations this world book is attached to (I/O-free).

        Args:
            rows: ``{"conversation_id": str, "title": str}`` entries.
        """
        self._attachment_rows = list(rows)
        table = self.query_one("#personas-lore-attachments-table", DataTable)
        table.clear()
        for row in self._attachment_rows:
            table.add_row(
                Text(str(row.get("title") or "(untitled)")),
                Text(str(row.get("conversation_id") or "")),
                key=str(row.get("conversation_id")),
            )
        empty = self.query_one("#personas-lore-attachments-empty", Static)
        empty.display = not self._attachment_rows
        table.display = bool(self._attachment_rows)
        self._sync_attachment_action_buttons()

    def _selected_attachment_id(self) -> str | None:
        table = self.query_one("#personas-lore-attachments-table", DataTable)
        if table.row_count == 0 or table.cursor_row is None or table.cursor_row < 0:
            return None
        try:
            return str(
                table.coordinate_to_cell_key((table.cursor_row, 0)).row_key.value
            )
        except Exception:
            return None

    def apply_enabled(self, enabled: bool) -> None:
        """Reflect an externally-toggled enabled flag without touching other fields."""
        self._set_enabled_switch(bool(enabled))

    def clear(self) -> None:
        """Reset the widget to its unloaded state.

        Returns:
            None.
        """
        self._entries = []
        self._loaded_settings = None
        self._last_dirty_sent = False
        self.clear_entry_form()
        self.query_one("#personas-lore-entries-table", DataTable).clear()
        self.query_one("#personas-lore-name", Input).value = ""
        self.query_one("#personas-lore-description", TextArea).text = ""
        self.query_one("#personas-lore-scan-depth", Input).value = "3"
        self.query_one("#personas-lore-token-budget", Input).value = "500"
        self.query_one("#personas-lore-recursive", Switch).value = False
        self._set_enabled_switch(True)
        self.load_attachments([])
        self.query_one("#personas-lore-status", Static).update("")
        self._sync_entry_action_buttons()
        self._sync_discard_button()

    def _set_enabled_switch(self, value: bool) -> None:
        """Set the Settings-tab Enabled switch without echoing a Toggled message.

        Guards with ``_suppress_enabled_toggle`` so programmatic updates
        (load_book/apply_enabled/clear) never round-trip back out as a
        user-driven ``LoreBookEnableToggled``. When the switch's value does
        not actually change, Textual never fires ``Switch.Changed`` at all,
        so the deferred reset below clears the guard on the next refresh
        instead of leaving it stuck (which would otherwise swallow the next
        real user toggle).
        """
        self._suppress_enabled_toggle = True
        self.query_one("#personas-lore-enabled", Switch).value = value
        self.call_after_refresh(self._clear_enabled_toggle_guard)

    def _clear_enabled_toggle_guard(self) -> None:
        self._suppress_enabled_toggle = False

    @property
    def selected_entry_id(self) -> str | None:
        table = self.query_one("#personas-lore-entries-table", DataTable)
        if not self._entries or table.cursor_row is None or table.cursor_row < 0:
            return None
        try:
            row_key = table.coordinate_to_cell_key((table.cursor_row, 0)).row_key
            return str(row_key.value)
        except Exception:
            return None

    def entry_ids_in_order(self) -> list[str]:
        return [str(e.get("id")) for e in self._entries]

    def _next_insertion_order(self) -> int:
        """Insertion order for a NEW entry: after the current maximum.

        Existing ``insertion_order`` values may be non-contiguous (e.g. imported
        books), so ``len(self._entries)`` is wrong — it could sort a new entry
        ahead of existing ones.

        Returns:
            int: ``max(existing insertion_order) + 1`` (0 when there are none).
        """
        return (
            max((int(e.get("insertion_order") or 0) for e in self._entries), default=-1)
            + 1
        )

    def entry_form_payload(self) -> dict | None:
        """API-named entry payload from the form; None + inline error when invalid.

        Returns:
            dict | None: The entry payload keyed by API field names
            (``keys``, ``content``, ``position``, ``enabled``,
            ``insertion_order``, ``priority``, ``case_sensitive``, ``selective``,
            ``secondary_keys``, ``regex``), or ``None`` if keys/content are empty
            or priority is out of bounds.
        """
        error = self.query_one("#personas-lore-entry-error", Static)
        raw_keys = self.query_one("#personas-lore-entry-keys", Input).value
        keys = [k.strip() for k in raw_keys.split(",") if k.strip()]
        content = self.query_one("#personas-lore-entry-content", TextArea).text
        if not keys:
            error.update("At least one key is required.")
            return None
        if not content.strip():
            error.update("Entry content is required.")
            return None
        position = str(self.query_one("#personas-lore-entry-position", Select).value)
        raw_pri = (
            self.query_one("#personas-lore-entry-priority", Input).value.strip() or "0"
        )
        try:
            priority = int(raw_pri)
            if not 0 <= priority <= 100:
                raise ValueError
        except ValueError:
            error.update("Priority must be a whole number 0–100.")
            return None
        error.update("")
        enabled = bool(self.query_one("#personas-lore-entry-enabled", Switch).value)
        case_sensitive = bool(
            self.query_one("#personas-lore-entry-case-sensitive", Switch).value
        )
        selective = bool(self.query_one("#personas-lore-entry-selective", Switch).value)
        regex = bool(self.query_one("#personas-lore-entry-regex", Switch).value)
        raw_secondary = self.query_one(
            "#personas-lore-entry-secondary-keys", Input
        ).value
        secondary_keys = [k.strip() for k in raw_secondary.split(",") if k.strip()]
        selected_id = self.selected_entry_id
        entry = (
            next((e for e in self._entries if str(e.get("id")) == selected_id), None)
            if selected_id is not None
            else None
        )
        if entry is not None:
            # Editing an existing entry keeps its own order.
            insertion_order = int(entry.get("insertion_order") or 0)
        else:
            insertion_order = self._next_insertion_order()
        return {
            "keys": keys,
            "content": content,
            "position": position,
            "priority": priority,
            "enabled": enabled,
            "insertion_order": insertion_order,
            "case_sensitive": case_sensitive,
            "selective": selective,
            "secondary_keys": secondary_keys,
            "regex": regex,
        }

    def settings_snapshot(self) -> tuple:
        """Capture raw submitted controls without normalizing unfinished input.

        Enabled is the last field (``has_unsaved_settings`` leaves it out).
        """
        return (
            self.query_one("#personas-lore-name", Input).value,
            self.query_one("#personas-lore-description", TextArea).text,
            self.query_one("#personas-lore-scan-depth", Input).value,
            self.query_one("#personas-lore-token-budget", Input).value,
            self.query_one("#personas-lore-recursive", Switch).value,
            self.query_one("#personas-lore-enabled", Switch).value,
        )

    @property
    def has_unsaved_settings(self) -> bool:
        """Whether the Settings tab differs from the book as loaded or saved.

        TASK-33910.48 interim (owner ruling 2026-11-05): only the import
        landing reads this; B9a (TASK-33910.14) replaces it with a lore
        settings domain in the unsaved-changes aggregate. Enabled is not part
        of the draft: each toggle saves at once (``LoreBookEnableToggled``).
        """
        return (
            self._loaded_settings is not None
            and self.settings_snapshot()[:-1] != self._loaded_settings[:-1]
        )

    def mark_settings_saved(self, submitted_snapshot: tuple) -> None:
        """Take the saved controls as the new baseline; newer edits stay unsaved.

        Args:
            submitted_snapshot: ``settings_snapshot()`` when Save was pressed.
        """
        self._loaded_settings = tuple(submitted_snapshot)
        self._last_dirty_sent = self.has_unsaved_settings
        self._sync_discard_button()

    def _validate_settings_form(self) -> str | None:
        """Validate numeric settings fields before saving; None when valid."""
        raw_scan = self.query_one("#personas-lore-scan-depth", Input).value.strip() or "3"
        try:
            scan_depth = int(raw_scan)
            if scan_depth < 1:
                raise ValueError
        except ValueError:
            return "Scan depth must be a whole number >= 1."
        raw_budget = (
            self.query_one("#personas-lore-token-budget", Input).value.strip() or "500"
        )
        try:
            token_budget = int(raw_budget)
            if token_budget < 0:
                raise ValueError
        except ValueError:
            return "Token budget must be a whole number >= 0."
        return None

    def settings_payload(self) -> dict:
        raw_scan_depth = (
            self.query_one("#personas-lore-scan-depth", Input).value.strip() or "3"
        )
        try:
            scan_depth = int(raw_scan_depth)
        except ValueError:
            scan_depth = 3
        raw_token_budget = (
            self.query_one("#personas-lore-token-budget", Input).value.strip() or "500"
        )
        try:
            token_budget = int(raw_token_budget)
        except ValueError:
            token_budget = 500
        return {
            "name": self.query_one("#personas-lore-name", Input).value.strip(),
            "description": self.query_one("#personas-lore-description", TextArea).text,
            "scan_depth": scan_depth,
            "token_budget": token_budget,
            "recursive_scanning": bool(
                self.query_one("#personas-lore-recursive", Switch).value
            ),
            "enabled": bool(self.query_one("#personas-lore-enabled", Switch).value),
        }

    def set_status(self, message: str) -> None:
        self.query_one("#personas-lore-status", Static).update(message)

    def _regex_payload_error(self, payload: dict) -> str | None:
        """Return a user-facing error if the payload is a regex entry with an
        invalid/too-complex key or secondary-key pattern, else None."""
        if not payload.get("regex"):
            return None
        for pat in list(payload.get("keys", [])) + list(
            payload.get("secondary_keys", [])
        ):
            try:
                validate_regex_pattern(pat)
            except ValueError as exc:
                return str(exc)
        return None

    # ----- events -----

    def _fill_form_from_entry(self, entry_id: str) -> None:
        """Sync the entry form fields from ``entry_id``'s current data."""
        entry = next((e for e in self._entries if str(e.get("id")) == entry_id), None)
        if entry is None:
            return
        if (
            self._loaded_entry_id is not None
            and self._loaded_entry_id != entry_id
            and self.has_unsaved_entry_edits()
        ):
            self.set_status(
                "Unsaved entry edits were replaced — press Update to save before switching rows."
            )
        self.query_one("#personas-lore-entry-keys", Input).value = ", ".join(
            str(k) for k in (entry.get("keys") or [])
        )
        self.query_one("#personas-lore-entry-content", TextArea).text = str(
            entry.get("content") or ""
        )
        position = str(entry.get("position") or "before_char")
        if position in {p[0] for p in POSITIONS}:
            self.query_one("#personas-lore-entry-position", Select).value = position
        self.query_one("#personas-lore-entry-priority", Input).value = str(
            entry.get("priority") or 0
        )
        self.query_one("#personas-lore-entry-enabled", Switch).value = bool(
            entry.get("enabled", True)
        )
        self.query_one("#personas-lore-entry-case-sensitive", Switch).value = bool(
            entry.get("case_sensitive", False)
        )
        self.query_one("#personas-lore-entry-selective", Switch).value = bool(
            entry.get("selective", False)
        )
        self.query_one("#personas-lore-entry-regex", Switch).value = bool(
            entry.get("regex", False)
        )
        self.query_one("#personas-lore-entry-secondary-keys", Input).value = ", ".join(
            str(k) for k in (entry.get("secondary_keys") or [])
        )
        self._sync_secondary_keys_disabled()
        self._loaded_entry_id = entry_id
        self._loaded_entry_snapshot = self._entry_form_snapshot()

    @on(DataTable.RowSelected, "#personas-lore-entries-table")
    def _row_selected(self, event: DataTable.RowSelected) -> None:
        event.stop()
        self._fill_form_from_entry(str(event.row_key.value))
        self._sync_entry_action_buttons()

    @on(DataTable.RowHighlighted, "#personas-lore-entries-table")
    def _row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        # Arrow-key navigation only fires RowHighlighted (not RowSelected), so
        # without this the form silently keeps stale values from a prior row
        # while selected_entry_id tracks the cursor. This also fires on the
        # programmatic cursor moves update_entries triggers on reload, which
        # is fine: it refreshes from the fresh list.
        event.stop()
        if event.row_key is not None and event.row_key.value is not None:
            self._fill_form_from_entry(str(event.row_key.value))
        self._sync_entry_action_buttons()

    @on(DataTable.RowSelected, "#personas-lore-attachments-table")
    @on(DataTable.RowHighlighted, "#personas-lore-attachments-table")
    def _attachment_row_changed(self, event: Message) -> None:
        event.stop()
        self._sync_attachment_action_buttons()

    @on(Button.Pressed, "#personas-lore-entry-add")
    def _add_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        payload = self.entry_form_payload()
        if payload is not None:
            err = self._regex_payload_error(payload)
            if err:
                self.query_one("#personas-lore-entry-error", Static).update(err)
                self.set_status(err)
                return
            # A NEW entry always appends after the current maximum
            # insertion_order, regardless of which row is selected in the form.
            payload["insertion_order"] = self._next_insertion_order()
            self.post_message(LoreEntryAddRequested(payload))

    @on(Button.Pressed, "#personas-lore-entry-update")
    def _update_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        entry_id = self.selected_entry_id
        if entry_id is None:
            self.set_status("Select an entry row first.")
            return
        payload = self.entry_form_payload()
        if payload is not None:
            err = self._regex_payload_error(payload)
            if err:
                self.query_one("#personas-lore-entry-error", Static).update(err)
                self.set_status(err)
                return
            self.post_message(LoreEntryUpdateRequested(entry_id, payload))

    @on(Button.Pressed, "#personas-lore-entry-delete")
    def _delete_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        entry_id = self.selected_entry_id
        if entry_id is None:
            self.set_status("Select an entry row first.")
            return
        self.post_message(LoreEntryDeleteRequested(entry_id))

    def _post_reorder(self, offset: int) -> None:
        entry_id = self.selected_entry_id
        ids = self.entry_ids_in_order()
        if entry_id is None or entry_id not in ids:
            self.set_status("Select an entry row first.")
            return
        index = ids.index(entry_id)
        target = index + offset
        if not 0 <= target < len(ids):
            return
        ids[index], ids[target] = ids[target], ids[index]
        self.post_message(LoreEntriesReorderRequested(ids))

    @on(Button.Pressed, "#personas-lore-entry-move-up")
    def _up_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self._post_reorder(-1)

    @on(Button.Pressed, "#personas-lore-entry-move-down")
    def _down_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self._post_reorder(1)

    @on(Button.Pressed, "#personas-lore-settings-save")
    def _settings_save_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        err = self._validate_settings_form()
        if err:
            self.set_status(err)
            return
        self.post_message(
            LoreBookSettingsSaveRequested(
                self.settings_payload(), submitted_snapshot=self.settings_snapshot()
            )
        )

    def discard_unsaved_settings(self) -> None:
        """Restore the Settings tab controls from the last loaded snapshot."""
        if self._loaded_settings is None:
            return
        name, description, scan_depth, token_budget, recursive, _enabled = (
            self._loaded_settings
        )
        self.query_one("#personas-lore-name", Input).value = str(name)
        self.query_one("#personas-lore-description", TextArea).text = str(description)
        self.query_one("#personas-lore-scan-depth", Input).value = str(scan_depth)
        self.query_one("#personas-lore-token-budget", Input).value = str(token_budget)
        self.query_one("#personas-lore-recursive", Switch).value = bool(recursive)
        self._sync_dirty_state()

    @on(Button.Pressed, "#personas-lore-settings-discard")
    def _settings_discard_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if self._loaded_settings is None:
            return
        self.discard_unsaved_settings()
        self.set_status("Settings changes discarded.")

    @on(Button.Pressed, "#personas-lore-export")
    def _export_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.post_message(LoreBookExportRequested())

    @on(Button.Pressed, "#personas-lore-attach-add")
    def _attach_add(self, event: Button.Pressed) -> None:
        event.stop()
        self.post_message(LoreAttachRequested())

    @on(Button.Pressed, "#personas-lore-attach-detach")
    def _attach_detach(self, event: Button.Pressed) -> None:
        event.stop()
        conversation_id = self._selected_attachment_id()
        if conversation_id is None:
            self.set_status("Select an attached conversation first.")
            return
        self.post_message(LoreDetachRequested(conversation_id))

    @on(Switch.Changed, "#personas-lore-enabled")
    def _enabled_changed(self, event: Switch.Changed) -> None:
        event.stop()
        if self._suppress_enabled_toggle:
            # A programmatic set (load_book/apply_enabled/clear) triggered this
            # Changed message; consume the flag without echoing it back out.
            self._suppress_enabled_toggle = False
            return
        self.post_message(LoreBookEnableToggled(bool(event.value)))

    @on(Switch.Changed, "#personas-lore-entry-selective")
    def _selective_changed(self, event: Switch.Changed) -> None:
        event.stop()
        self._sync_secondary_keys_disabled()

    def _sync_dirty_state(self) -> None:
        """Recompute settings dirty state and post ``LoreSettingsEdited`` on transitions."""
        if self._loaded_settings is None:
            return
        is_dirty = self.has_unsaved_settings
        self._sync_discard_button()
        if is_dirty != self._last_dirty_sent:
            self._last_dirty_sent = is_dirty
            self.post_message(LoreSettingsEdited(is_dirty))

    @on(Input.Changed, "#personas-lore-name")
    @on(Input.Changed, "#personas-lore-scan-depth")
    @on(Input.Changed, "#personas-lore-token-budget")
    @on(TextArea.Changed, "#personas-lore-description")
    @on(Switch.Changed, "#personas-lore-recursive")
    def _settings_edited(self, event: Message) -> None:
        self._sync_dirty_state()


__all__ = [
    "LoreAttachRequested",
    "LoreBookEnableToggled",
    "LoreBookExportRequested",
    "LoreBookSettingsSaveRequested",
    "LoreDetachRequested",
    "LoreEntriesReorderRequested",
    "LoreEntryAddRequested",
    "LoreEntryDeleteRequested",
    "LoreEntryUpdateRequested",
    "LoreSettingsEdited",
    "POSITION_LABELS",
    "POSITIONS",
    "PersonasLoreDetailWidget",
]
