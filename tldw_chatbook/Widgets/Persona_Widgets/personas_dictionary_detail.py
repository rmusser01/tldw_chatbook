"""Center detail widget for the Roleplay Dictionaries mode (Entries + Settings)."""

from __future__ import annotations

from typing import Any

from loguru import logger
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
    OptionList,
    Select,
    Static,
    Switch,
    TabbedContent,
    TabPane,
    TextArea,
)
from textual.widgets.option_list import Option

from .personas_dictionary_validation import validate_entries

STRATEGIES = (
    "sorted_evenly",
    "list_order",
    "character_lore_first",
    "global_lore_first",
)

STRATEGY_LABELS: dict[str, str] = {
    "sorted_evenly": "Sorted evenly",
    "list_order": "Stored list order",
    "character_lore_first": "Character lore first",
    "global_lore_first": "Global lore first",
}

STRATEGY_OPTIONS = tuple((STRATEGY_LABELS[s], s) for s in STRATEGIES)

_VALIDATION_CODE_LABELS: dict[str, str] = {
    "invalid_regex": "Regex",
    "case_flag_on_regex": "Warning",
    "duplicate_pattern": "Duplicate",
    "probability_zero": "Warning",
    "malformed_probability": "Warning",
}


def _prob_pct(value: Any) -> int:
    """Probability as displayed percent; malformed values fall back to 100."""
    try:
        return round(float(value if value is not None else 1.0) * 100)
    except (TypeError, ValueError):
        return 100


class DictionaryEntryAddRequested(Message):
    def __init__(self, payload: dict) -> None:
        super().__init__()
        self.payload = payload


class DictionaryEntryUpdateRequested(Message):
    def __init__(self, entry_id: str, payload: dict) -> None:
        super().__init__()
        self.entry_id = entry_id
        self.payload = payload


class DictionaryEntryDeleteRequested(Message):
    def __init__(self, entry_id: str) -> None:
        super().__init__()
        self.entry_id = entry_id


class DictionaryEntriesReorderRequested(Message):
    def __init__(self, entry_ids: list[str]) -> None:
        super().__init__()
        self.entry_ids = entry_ids


class DictionarySettingsSaveRequested(Message):
    def __init__(
        self, payload: dict, *, submitted_snapshot: dict | None = None
    ) -> None:
        super().__init__()
        self.payload = payload
        self.submitted_snapshot = submitted_snapshot


class DictionarySettingsEdited(Message):
    """The settings dirty state transitioned (either direction)."""

    def __init__(self, is_dirty: bool) -> None:
        super().__init__()
        self.is_dirty = is_dirty


class DictionaryVersionViewRequested(Message):
    """Request to load and display a read-only snapshot of a prior version."""

    def __init__(self, revision: int) -> None:
        """Initialize the message.

        Args:
            revision: The version number whose snapshot should be shown.
        """
        super().__init__()
        self.revision = revision


class DictionaryVersionRevertRequested(Message):
    """Request to revert the dictionary's current state to a prior version."""

    def __init__(self, revision: int) -> None:
        """Initialize the message.

        Args:
            revision: The version number to restore as the current version.
        """
        super().__init__()
        self.revision = revision


class DictionaryExportRequested(Message):
    """Request to export the selected dictionary to a file."""

    def __init__(self, fmt: str) -> None:
        """Initialize the message.

        Args:
            fmt: The export format, either ``"json"`` or ``"markdown"``.
        """
        super().__init__()
        self.fmt = fmt


class DictionaryAttachRequested(Message):
    """Request the attach-to-conversation picker for the current dictionary."""


class DictionaryDetachRequested(Message):
    """Detach the current dictionary from one conversation.

    Args:
        conversation_id: The conversation to detach from (string id).
    """

    def __init__(self, conversation_id: str) -> None:
        super().__init__()
        self.conversation_id = conversation_id


class PersonasDictionaryDetailWidget(Vertical):
    """Entries + Settings tabs for one dictionary. Emits intents; owns no I/O."""

    BUNDLED_CSS = """
    PersonasDictionaryDetailWidget {
        height: 1fr;
        min-height: 0;
    }
    PersonasDictionaryDetailWidget #personas-dict-entries-scroll,
    PersonasDictionaryDetailWidget #personas-dict-settings-scroll {
        height: 1fr;
    }
    PersonasDictionaryDetailWidget #personas-dict-entries-table {
        min-height: 6;
        max-height: 12;
    }
    PersonasDictionaryDetailWidget .personas-dict-form-row {
        height: auto;
    }
    PersonasDictionaryDetailWidget .personas-dict-field-label {
        width: auto;
        height: 1;
        color: $ds-text-muted;
    }
    PersonasDictionaryDetailWidget #personas-dict-entry-replacement,
    PersonasDictionaryDetailWidget #personas-dict-description {
        height: 4;
    }
    PersonasDictionaryDetailWidget #personas-dict-entry-error {
        width: 1fr;
        height: auto;
        color: $ds-status-error-readable;
        padding-left: 1;
    }
    PersonasDictionaryDetailWidget #personas-dict-status {
        height: 1;
    }
    PersonasDictionaryDetailWidget #personas-dict-validation {
        height: auto;
        max-height: 5;
    }
    PersonasDictionaryDetailWidget #personas-dict-stats-body {
        height: auto;
    }
    PersonasDictionaryDetailWidget #personas-dict-versions-table {
        height: auto;
        max-height: 8;
    }
    PersonasDictionaryDetailWidget #personas-dict-version-snapshot {
        height: auto;
    }
    PersonasDictionaryDetailWidget #personas-dict-attachments-table {
        height: auto;
        max-height: 8;
    }
    PersonasDictionaryDetailWidget .personas-work-form-row {
        height: $ds-height-auto;
        align-vertical: middle;
    }
    PersonasDictionaryDetailWidget .personas-work-form-label {
        width: $ds-width-auto;
        margin-right: $ds-space-1;
    }
    PersonasDictionaryDetailWidget .personas-work-form-control {
        width: $ds-width-fill;
        min-width: $ds-size-5;
        margin-right: $ds-space-1;
    }
    PersonasDictionaryDetailWidget .personas-work-form-switch {
        width: $ds-width-auto;
        height: $ds-size-1;
        border: none;
        padding: $ds-space-0;
        margin-right: $ds-space-1;
    }
    PersonasDictionaryDetailWidget .personas-work-form-btn {
        width: $ds-width-auto;
        min-width: $ds-size-0;
        padding: $ds-space-0 $ds-space-1;
        margin-right: $ds-space-1;
    }
    PersonasDictionaryDetailWidget .personas-work-field-label {
        width: $ds-width-auto;
        height: $ds-size-1;
        color: $ds-text-muted;
    }
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._entries: list[dict] = []
        self._loaded_settings: dict | None = (
            None  # last-loaded settings snapshot; dirty = value diff
        )
        self._last_dirty_sent: bool = (
            False  # last dirty state posted via DictionarySettingsEdited
        )
        self._loaded_entry_snapshot: dict | None = None
        self._loaded_entry_id: str | None = None
        self._validation_findings: list = []  # index-aligned with the validation OptionList's options
        self._attachment_rows: list[dict] = []

    # ----- compose -----

    def compose(self) -> ComposeResult:
        """Build the Entries and Settings tab panes.

        Returns:
            ComposeResult: The child widgets that make up this container
            (the tabbed Entries/Settings layout plus the status line).
        """
        with TabbedContent(id="personas-dict-tabs"):
            with TabPane("Entries", id="personas-dict-tab-entries"):
                with VerticalScroll(id="personas-dict-entries-scroll"):
                    yield DataTable(id="personas-dict-entries-table", cursor_type="row")
                    yield Static("", id="personas-dict-entry-error", markup=False)
                    with Horizontal(classes="personas-dict-form-row personas-work-form-row"):
                        yield Static(
                            "Pattern",
                            id="personas-dict-entry-pattern-label",
                            classes="personas-dict-field-label personas-work-form-label",
                            markup=False,
                        )
                        yield Input(
                            placeholder="Pattern (literal or /regex/flags)",
                            id="personas-dict-entry-pattern",
                            classes="personas-work-form-control",
                        )
                        yield Static(
                            "Group",
                            classes="personas-work-form-label",
                            markup=False,
                        )
                        yield Input(
                            placeholder="Group",
                            id="personas-dict-entry-group",
                            classes="personas-work-form-control",
                        )
                    with Horizontal(classes="personas-dict-form-row personas-work-form-row"):
                        yield Static(
                            "Prob %",
                            classes="personas-work-form-label",
                            markup=False,
                        )
                        yield Input(
                            placeholder="0–100",
                            id="personas-dict-entry-probability",
                            value="100",
                            classes="personas-work-form-control",
                        )
                        yield Static(
                            "Max",
                            classes="personas-work-form-label",
                            markup=False,
                        )
                        yield Input(
                            placeholder="Max repl.",
                            id="personas-dict-entry-max-repl",
                            value="1",
                            classes="personas-work-form-control",
                        )
                        yield Static(
                            "Pri",
                            classes="personas-work-form-label",
                            markup=False,
                        )
                        yield Input(
                            placeholder="Priority",
                            id="personas-dict-entry-priority",
                            value="0",
                            classes="personas-work-form-control",
                        )
                    with Horizontal(classes="personas-dict-form-row personas-work-form-row"):
                        yield Static(
                            "Regex",
                            classes="personas-work-form-label",
                            markup=False,
                        )
                        yield Switch(
                            value=False,
                            id="personas-dict-entry-regex",
                            classes="personas-work-form-switch",
                            tooltip="Regex pattern",
                        )
                        yield Static(
                            "Enabled",
                            classes="personas-work-form-label",
                            markup=False,
                        )
                        yield Switch(
                            value=True,
                            id="personas-dict-entry-enabled",
                            classes="personas-work-form-switch",
                            tooltip="Entry enabled",
                        )
                    with Horizontal(classes="personas-dict-form-row personas-work-form-row"):
                        yield Static(
                            "Case-sensitive",
                            classes="personas-work-form-label",
                            markup=False,
                        )
                        yield Switch(
                            value=False,
                            id="personas-dict-entry-case",
                            classes="personas-work-form-switch",
                            tooltip="Case-sensitive (literal keys)",
                        )
                    yield Static(
                        "Replacement",
                        id="personas-dict-entry-replacement-label",
                        classes="personas-dict-field-label personas-work-field-label",
                        markup=False,
                    )
                    yield TextArea(id="personas-dict-entry-replacement")
                    with Horizontal(classes="personas-dict-form-row personas-work-form-row"):
                        yield Button(
                            "Add",
                            id="personas-dict-entry-add",
                            classes="console-action-secondary personas-work-form-btn",
                        )
                        yield Button(
                            "Update",
                            id="personas-dict-entry-update",
                            classes="console-action-secondary personas-work-form-btn",
                            disabled=True,
                            tooltip="Select an entry row first.",
                        )
                        yield Button(
                            "Delete",
                            id="personas-dict-entry-delete",
                            classes="console-action-secondary personas-destructive personas-work-form-btn",
                            disabled=True,
                            tooltip="Select an entry row first.",
                        )
                        yield Button(
                            "Move up",
                            id="personas-dict-entry-up",
                            classes="console-action-secondary personas-work-form-btn",
                            disabled=True,
                            tooltip="Select an entry row first.",
                        )
                        yield Button(
                            "Move down",
                            id="personas-dict-entry-down",
                            classes="console-action-secondary personas-work-form-btn",
                            disabled=True,
                            tooltip="Select an entry row first.",
                        )
                    yield OptionList(id="personas-dict-validation")
            with TabPane("Settings", id="personas-dict-tab-settings"):
                with VerticalScroll(id="personas-dict-settings-scroll"):
                    yield Static(
                        "Name",
                        id="personas-dict-name-label",
                        classes="personas-dict-field-label personas-work-field-label",
                        markup=False,
                    )
                    yield Input(placeholder="Name", id="personas-dict-name")
                    yield Static(
                        "Description",
                        id="personas-dict-description-label",
                        classes="personas-dict-field-label personas-work-field-label",
                        markup=False,
                    )
                    yield TextArea(id="personas-dict-description")
                    yield Static(
                        "Injection strategy",
                        id="personas-dict-strategy-label",
                        classes="personas-dict-field-label personas-work-field-label",
                        markup=False,
                    )
                    yield Select(
                        STRATEGY_OPTIONS,
                        id="personas-dict-strategy",
                        value="sorted_evenly",
                        allow_blank=False,
                    )
                    yield Static(
                        "Token budget",
                        id="personas-dict-max-tokens-label",
                        classes="personas-dict-field-label personas-work-field-label",
                        markup=False,
                    )
                    yield Input(
                        placeholder="Token budget",
                        id="personas-dict-max-tokens",
                        value="1000",
                    )
                    with Horizontal(classes="personas-dict-form-row personas-work-form-row"):
                        yield Static(
                            "Enabled",
                            classes="personas-work-form-label",
                            markup=False,
                        )
                        yield Switch(
                            value=True,
                            id="personas-dict-enabled",
                            classes="personas-work-form-switch",
                        )
                    with Horizontal(classes="personas-dict-form-row personas-work-form-row"):
                        yield Button(
                            "Save settings",
                            id="personas-dict-settings-save",
                            classes="console-action-primary personas-work-form-btn",
                        )
                        yield Button(
                            "Discard",
                            id="personas-dict-settings-discard",
                            classes="console-action-secondary personas-work-form-btn",
                            disabled=True,
                            tooltip="No unsaved settings changes to discard.",
                        )
                    with Horizontal(classes="personas-dict-form-row personas-work-form-row"):
                        yield Button(
                            "Export JSON",
                            id="personas-dict-export-json",
                            classes="console-action-secondary personas-work-form-btn",
                        )
                        yield Button(
                            "Export Markdown",
                            id="personas-dict-export-md",
                            classes="console-action-secondary personas-work-form-btn",
                        )
                    yield Static(
                        "Exports read the last saved state.",
                        id="personas-dict-export-note",
                        markup=False,
                        classes="destination-purpose",
                    )
            with TabPane("Stats", id="personas-dict-tab-stats"):
                yield Static("", id="personas-dict-stats-body", markup=False)
            with TabPane("Versions", id="personas-dict-tab-versions"):
                yield DataTable(id="personas-dict-versions-table", cursor_type="row")
                with Horizontal(classes="personas-dict-form-row personas-work-form-row"):
                    yield Button(
                        "View",
                        id="personas-dict-version-view",
                        classes="console-action-secondary personas-work-form-btn",
                        disabled=True,
                        tooltip="Select a version row first.",
                    )
                    yield Button(
                        "Revert…",
                        id="personas-dict-version-revert",
                        classes="console-action-secondary personas-work-form-btn",
                        disabled=True,
                        tooltip="Select a version row first.",
                    )
                yield Static("", id="personas-dict-version-snapshot", markup=False)
            with TabPane("Attachments", id="personas-dict-tab-attachments"):
                yield Static(
                    "Not attached to any conversation yet.",
                    id="personas-dict-attachments-empty",
                    markup=False,
                )
                yield DataTable(id="personas-dict-attachments-table", cursor_type="row")
                with Horizontal(classes="personas-dict-form-row personas-work-form-row"):
                    yield Button(
                        "Attach to conversation…",
                        id="personas-dict-attach-add",
                        classes="console-action-secondary personas-work-form-btn",
                    )
                    yield Button(
                        "Detach",
                        id="personas-dict-attach-detach",
                        classes="console-action-secondary personas-work-form-btn",
                        disabled=True,
                        tooltip="Select an attached conversation first.",
                    )
        yield Static("", id="personas-dict-status", markup=False)

    def on_mount(self) -> None:
        """Register the entries table's columns once the widget is mounted.

        Returns:
            None.
        """
        table = self.query_one("#personas-dict-entries-table", DataTable)
        table.add_columns("Pattern", "Replacement", "Type", "Prob %", "Group", "Priority")
        versions_table = self.query_one("#personas-dict-versions-table", DataTable)
        versions_table.add_columns("Rev", "Action", "Name", "Created")
        self.query_one("#personas-dict-attachments-table", DataTable).add_columns(
            "Conversation", "ID"
        )
        self._loaded_entry_snapshot = self._entry_form_snapshot()
        self._sync_entry_action_buttons()
        self._sync_version_action_buttons()
        self._sync_attachment_action_buttons()
        self._sync_discard_button()

    def _sync_entry_action_buttons(self) -> None:
        has_selection = self.selected_entry_id is not None
        for button_id, enabled_tip in (
            ("#personas-dict-entry-update", "Update the selected entry."),
            ("#personas-dict-entry-delete", "Delete the selected entry."),
            ("#personas-dict-entry-up", "Move the selected entry up."),
            ("#personas-dict-entry-down", "Move the selected entry down."),
        ):
            btn = self.query_one(button_id, Button)
            btn.disabled = not has_selection
            btn.tooltip = enabled_tip if has_selection else "Select an entry row first."

    def _sync_version_action_buttons(self) -> None:
        has_selection = self._selected_revision() is not None
        for button_id, enabled_tip in (
            ("#personas-dict-version-view", "Inspect the selected version snapshot."),
            ("#personas-dict-version-revert", "Revert to the selected version."),
        ):
            btn = self.query_one(button_id, Button)
            btn.disabled = not has_selection
            btn.tooltip = enabled_tip if has_selection else "Select a version row first."

    def _sync_attachment_action_buttons(self) -> None:
        has_selection = self._selected_attachment_id() is not None
        btn = self.query_one("#personas-dict-attach-detach", Button)
        btn.disabled = not has_selection
        btn.tooltip = (
            "Detach from the selected conversation."
            if has_selection
            else "Select an attached conversation first."
        )

    def _sync_discard_button(self) -> None:
        dirty = self.has_unsaved_settings
        btn = self.query_one("#personas-dict-settings-discard", Button)
        btn.disabled = not dirty
        btn.tooltip = (
            "Discard unsaved settings changes."
            if dirty
            else "No unsaved settings changes to discard."
        )

    def _entry_form_snapshot(self) -> dict:
        """Capture raw entry-form values for dirty tracking."""
        return {
            "pattern": self.query_one("#personas-dict-entry-pattern", Input).value,
            "replacement": self.query_one(
                "#personas-dict-entry-replacement", TextArea
            ).text,
            "regex": bool(self.query_one("#personas-dict-entry-regex", Switch).value),
            "probability": self.query_one(
                "#personas-dict-entry-probability", Input
            ).value,
            "group": self.query_one("#personas-dict-entry-group", Input).value,
            "max_replacements": self.query_one(
                "#personas-dict-entry-max-repl", Input
            ).value,
            "enabled": bool(
                self.query_one("#personas-dict-entry-enabled", Switch).value
            ),
            "case_sensitive": bool(
                self.query_one("#personas-dict-entry-case", Switch).value
            ),
            "priority": self.query_one("#personas-dict-entry-priority", Input).value,
        }

    def clear_entry_form(self) -> None:
        """Reset all entry-form controls and clear entry dirty state."""
        self.query_one("#personas-dict-entry-pattern", Input).value = ""
        self.query_one("#personas-dict-entry-replacement", TextArea).text = ""
        self.query_one("#personas-dict-entry-regex", Switch).value = False
        self.query_one("#personas-dict-entry-probability", Input).value = "100"
        self.query_one("#personas-dict-entry-group", Input).value = ""
        self.query_one("#personas-dict-entry-max-repl", Input).value = "1"
        self.query_one("#personas-dict-entry-enabled", Switch).value = True
        self.query_one("#personas-dict-entry-case", Switch).value = False
        self.query_one("#personas-dict-entry-priority", Input).value = "0"
        self.query_one("#personas-dict-entry-error", Static).update("")
        self._loaded_entry_id = None
        self._loaded_entry_snapshot = self._entry_form_snapshot()

    def has_unsaved_entry_edits(self) -> bool:
        """Return whether the entry form has unsubmitted edits."""
        if self._loaded_entry_snapshot is None:
            return False
        return self._entry_form_snapshot() != self._loaded_entry_snapshot

    # ----- public API -----

    def load_dictionary(self, record: dict) -> None:
        """Fill settings + entries from a get_dictionary()/summary dict.

        Args:
            record: A normalized ``get_dictionary()`` (or list-summary) dict
                with name/description/strategy/max_tokens/enabled and entries.

        Returns:
            None.
        """
        self.clear_entry_form()
        self.query_one("#personas-dict-name", Input).value = str(
            record.get("name") or ""
        )
        self.query_one("#personas-dict-description", TextArea).text = str(
            record.get("description") or ""
        )
        strategy = str(record.get("strategy") or "sorted_evenly")
        if strategy in STRATEGIES:
            self.query_one("#personas-dict-strategy", Select).value = strategy
        self.query_one("#personas-dict-max-tokens", Input).value = str(
            record.get("max_tokens") or 1000
        )
        self.query_one("#personas-dict-enabled", Switch).value = bool(
            record.get("enabled", record.get("is_active", True))
        )
        self.update_entries(list(record.get("entries") or []))
        self.query_one("#personas-dict-status", Static).update("")
        self._loaded_settings = self._settings_snapshot()
        self._last_dirty_sent = False
        self._sync_discard_button()

    def update_entries(self, entries: list[dict]) -> None:
        """Re-render the entries table from a fresh service response.

        Args:
            entries: Normalized entry dicts (as returned by the dictionary
                service) to display, in application order.
        """
        self._entries = list(entries)
        table = self.query_one("#personas-dict-entries-table", DataTable)
        table.clear()
        for entry in self._entries:
            prob_pct = _prob_pct(entry.get("probability"))
            enabled = bool(entry.get("enabled", True))
            style = "dim" if not enabled else ""
            pattern_cell = Text(str(entry.get("pattern") or ""), style=style)
            if not enabled:
                pattern_cell.append("  off", style="dim")
            table.add_row(
                pattern_cell,
                Text(str(entry.get("replacement") or ""), style=style),
                Text(str(entry.get("type") or "literal"), style=style),
                Text(str(prob_pct), style=style),
                Text(str(entry.get("group") or ""), style=style),
                Text(str(int(entry.get("priority") or 0)), style=style),
                key=str(entry.get("id")),
            )
        if not self._entries:
            self.clear_entry_form()
        else:
            self._loaded_entry_id = None
            self.query_one("#personas-dict-entry-error", Static).update("")
        self._sync_entry_action_buttons()
        self._refresh_validation()

    def load_statistics(self, stats: dict | None, entries: list[dict]) -> None:
        """Render the Stats tab from service stats plus client-side enrichment.

        Args:
            stats: The service's get_statistics payload, or None when the
                fetch failed (entries-only rendering with a note).
            entries: The currently loaded API-named entry dicts.
        """
        literal = sum(1 for e in entries if (e.get("type") or "literal") != "regex")
        regex = len(entries) - literal
        disabled = sum(1 for e in entries if not e.get("enabled", True))
        tokens = sum(len(str(e.get("replacement") or "").split()) for e in entries)
        priorities = [int(e.get("priority") or 0) for e in entries] or [0]
        lines = [
            f"Entries: {stats.get('entry_count', len(entries)) if stats else len(entries)}"
            + ("" if stats else "  (service stats unavailable)"),
            f"Types — literal: {literal} · regex: {regex} · disabled: {disabled}",
            f"Approx. replacement tokens: {tokens}",
        ]
        if any(priorities):
            lines.append(f"Priority: {min(priorities)}..{max(priorities)}")
        if stats is not None:
            lines.append(
                f"Dictionary enabled: {'yes' if stats.get('enabled', True) else 'no'}"
            )
        self.query_one("#personas-dict-stats-body", Static).update("\n".join(lines))

    def load_versions(self, summaries: list[dict]) -> None:
        """Render version summaries (newest first, as the service returns them).

        Args:
            summaries: list_versions()["versions"] records (no snapshots).
        """
        table = self.query_one("#personas-dict-versions-table", DataTable)
        table.clear()
        for record in summaries:
            table.add_row(
                Text(str(record.get("revision"))),
                Text(str(record.get("action") or "")),
                Text(str(record.get("name") or "")),
                Text(str(record.get("created_at") or "")),
                key=str(record.get("revision")),
            )
        self.query_one("#personas-dict-version-snapshot", Static).update("")
        self._sync_version_action_buttons()

    def show_version_snapshot(self, record: dict) -> None:
        """Render a get_version() record as a summary line block.

        Args:
            record: The full version record including ``snapshot``.
        """
        snapshot = record.get("snapshot") or {}
        entries = snapshot.get("entries") or []
        lines = [
            f"rev {record.get('revision')} · {record.get('action')} · {record.get('created_at')}",
            f"name: {snapshot.get('name')} · entries: {len(entries)}",
            f"strategy: {snapshot.get('strategy')} · budget: {snapshot.get('max_tokens')}"
            f" · enabled: {'yes' if snapshot.get('enabled', True) else 'no'}",
        ]
        if snapshot.get("description"):
            lines.append(f"description: {str(snapshot.get('description'))[:80]}")
        self.query_one("#personas-dict-version-snapshot", Static).update(
            "\n".join(lines)
        )

    def _selected_revision(self) -> int | None:
        table = self.query_one("#personas-dict-versions-table", DataTable)
        if table.cursor_row is None or table.cursor_row < 0 or table.row_count == 0:
            return None
        try:
            key = table.coordinate_to_cell_key((table.cursor_row, 0)).row_key
            return int(str(key.value))
        except Exception:
            return None

    def load_attachments(self, rows: list[dict]) -> None:
        """Render the conversations this dictionary is attached to.

        Args:
            rows: ``{"conversation_id": str, "title": str}`` entries.
        """
        self._attachment_rows = list(rows)
        table = self.query_one("#personas-dict-attachments-table", DataTable)
        table.clear()
        for row in self._attachment_rows:
            table.add_row(
                Text(str(row.get("title") or "(untitled)")),
                Text(str(row.get("conversation_id") or "")),
                key=str(row.get("conversation_id")),
            )
        empty = self.query_one("#personas-dict-attachments-empty", Static)
        empty.display = not self._attachment_rows
        table.display = bool(self._attachment_rows)
        self._sync_attachment_action_buttons()

    def _selected_attachment_id(self) -> str | None:
        table = self.query_one("#personas-dict-attachments-table", DataTable)
        if table.row_count == 0 or table.cursor_row is None or table.cursor_row < 0:
            return None
        try:
            return str(
                table.coordinate_to_cell_key((table.cursor_row, 0)).row_key.value
            )
        except Exception:
            return None

    def _refresh_validation(self) -> None:
        """Recompute advisory findings for the current entry list.

        Options are added WITHOUT an id: two findings on the same entry
        (e.g. duplicate_pattern + probability_zero) share an entry_id, and
        Textual's OptionList raises DuplicateID on a repeated id. Instead,
        ``_validation_findings`` mirrors the panel's options 1:1 by index,
        and ``_validation_selected`` looks the finding up by
        ``event.option_index``.
        """
        panel = self.query_one("#personas-dict-validation", OptionList)
        panel.clear_options()
        try:
            findings = validate_entries(self._entries)
        except Exception:
            logger.opt(exception=True).warning(
                "Dictionary validation failed; panel left empty."
            )
            self._validation_findings = []
            return
        self._validation_findings = findings
        for finding in findings:
            pattern = next(
                (
                    str(e.get("pattern") or "")
                    for e in self._entries
                    if str(e.get("id")) == str(finding.entry_id)
                ),
                "",
            )
            label = _VALIDATION_CODE_LABELS.get(finding.code, "Warning")
            panel.add_option(
                Option(Text(f"{label}: {pattern} — {finding.message}"))
            )

    def apply_enabled(self, enabled: bool) -> None:
        """Reflect an externally-toggled enabled flag without touching other fields.

        Keeps the dirty-detection snapshot consistent so the flip itself never
        counts as a user edit, while any in-flight edits stay intact.
        """
        self.query_one("#personas-dict-enabled", Switch).value = bool(enabled)
        if self._loaded_settings is not None:
            self._loaded_settings["enabled"] = bool(enabled)
        self._sync_dirty_state()

    def clear(self) -> None:
        """Reset the widget to its unloaded state.

        Clears the cached entries, the dirty-detection settings snapshot,
        and the validation findings, and empties the entries table.

        Returns:
            None.
        """
        self._entries = []
        self._loaded_settings = None
        self._last_dirty_sent = False
        self._validation_findings = []
        self._attachment_rows = []
        self.clear_entry_form()
        self.query_one("#personas-dict-entries-table", DataTable).clear()
        self.query_one("#personas-dict-versions-table", DataTable).clear()
        self.query_one("#personas-dict-version-snapshot", Static).update("")
        attachments_table = self.query_one(
            "#personas-dict-attachments-table", DataTable
        )
        attachments_table.clear()
        attachments_table.display = False
        self.query_one("#personas-dict-attachments-empty", Static).display = True
        self._sync_entry_action_buttons()
        self._sync_version_action_buttons()
        self._sync_attachment_action_buttons()
        self._sync_discard_button()
        try:
            panel = self.query_one("#personas-dict-validation", OptionList)
        except Exception:
            return
        panel.clear_options()

    @property
    def selected_entry_id(self) -> str | None:
        table = self.query_one("#personas-dict-entries-table", DataTable)
        if not self._entries or table.cursor_row is None or table.cursor_row < 0:
            return None
        try:
            row_key = table.coordinate_to_cell_key((table.cursor_row, 0)).row_key
            return str(row_key.value)
        except Exception:
            return None

    def entry_ids_in_order(self) -> list[str]:
        return [str(e.get("id")) for e in self._entries]

    def form_payload(self) -> dict | None:
        """API-named entry payload from the form; None + inline error when invalid.

        Validates the pattern, probability, max-replacements, and priority
        fields, writing a human-readable message to the inline error Static
        the first time a check fails.

        Returns:
            dict | None: The entry payload keyed by API field names
            (``pattern``, ``replacement``, ``type``, ``probability``,
            ``group``, ``max_replacements``, ``enabled``, ``case_sensitive``,
            ``priority``), or ``None`` if the form contains invalid input.
        """
        error = self.query_one("#personas-dict-entry-error", Static)
        pattern = self.query_one("#personas-dict-entry-pattern", Input).value.strip()
        if not pattern:
            error.update("A pattern is required (an empty pattern can never fire).")
            return None
        raw_prob = (
            self.query_one("#personas-dict-entry-probability", Input).value.strip()
            or "100"
        )
        try:
            prob_pct = int(raw_prob)
            if not 0 <= prob_pct <= 100:
                raise ValueError
        except ValueError:
            error.update("Probability must be a whole number 0-100.")
            return None
        raw_max = (
            self.query_one("#personas-dict-entry-max-repl", Input).value.strip() or "1"
        )
        try:
            max_repl = int(raw_max)
            if max_repl < 1:
                raise ValueError
        except ValueError:
            error.update("Max replacements must be a positive whole number.")
            return None
        raw_priority = (
            self.query_one("#personas-dict-entry-priority", Input).value.strip() or "0"
        )
        try:
            priority = int(raw_priority)
        except ValueError:
            error.update("Priority must be a whole number.")
            return None
        error.update("")
        group = self.query_one("#personas-dict-entry-group", Input).value.strip()
        return {
            "pattern": pattern,
            "replacement": self.query_one(
                "#personas-dict-entry-replacement", TextArea
            ).text,
            "type": "regex"
            if self.query_one("#personas-dict-entry-regex", Switch).value
            else "literal",
            "probability": prob_pct / 100,
            "group": group or None,
            "max_replacements": max_repl,
            "enabled": bool(
                self.query_one("#personas-dict-entry-enabled", Switch).value
            ),
            "case_sensitive": bool(
                self.query_one("#personas-dict-entry-case", Switch).value
            ),
            "priority": priority,
        }

    def _settings_snapshot(self) -> dict:
        """Capture raw controls, including unfinished names and token budgets."""
        return {
            **self.settings_payload(),
            "name": self.query_one("#personas-dict-name", Input).value,
            "max_tokens": self.query_one("#personas-dict-max-tokens", Input).value,
        }

    @property
    def has_unsaved_settings(self) -> bool:
        """Whether current raw settings differ from the acknowledged form."""
        return (
            self._loaded_settings is not None
            and self._settings_snapshot() != self._loaded_settings
        )

    def mark_settings_saved(self, submitted_snapshot: dict) -> bool:
        """Acknowledge submitted controls without replacing a newer draft.

        Args:
            submitted_snapshot: Raw settings captured when Save was requested.

        Returns:
            Whether newer settings remain unsaved.
        """
        self._loaded_settings = dict(submitted_snapshot)
        self._last_dirty_sent = self.has_unsaved_settings
        self._sync_discard_button()
        return self._last_dirty_sent

    def settings_payload(self) -> dict:
        raw_tokens = (
            self.query_one("#personas-dict-max-tokens", Input).value.strip() or "1000"
        )
        try:
            max_tokens = max(1, int(raw_tokens))
        except ValueError:
            max_tokens = 1000
        return {
            "name": self.query_one("#personas-dict-name", Input).value.strip(),
            "description": self.query_one("#personas-dict-description", TextArea).text,
            "strategy": str(self.query_one("#personas-dict-strategy", Select).value),
            "max_tokens": max_tokens,
            "enabled": bool(self.query_one("#personas-dict-enabled", Switch).value),
        }

    def set_status(self, message: str) -> None:
        self.query_one("#personas-dict-status", Static).update(message)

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
        self.query_one("#personas-dict-entry-pattern", Input).value = str(
            entry.get("pattern") or ""
        )
        self.query_one("#personas-dict-entry-replacement", TextArea).text = str(
            entry.get("replacement") or ""
        )
        self.query_one("#personas-dict-entry-regex", Switch).value = (
            entry.get("type") == "regex"
        )
        self.query_one("#personas-dict-entry-probability", Input).value = str(
            _prob_pct(entry.get("probability"))
        )
        self.query_one("#personas-dict-entry-group", Input).value = str(
            entry.get("group") or ""
        )
        self.query_one("#personas-dict-entry-max-repl", Input).value = str(
            entry.get("max_replacements") or 1
        )
        self.query_one("#personas-dict-entry-enabled", Switch).value = bool(
            entry.get("enabled", True)
        )
        self.query_one("#personas-dict-entry-case", Switch).value = bool(
            entry.get("case_sensitive", False)
        )
        self.query_one("#personas-dict-entry-priority", Input).value = str(
            int(entry.get("priority") or 0)
        )
        self._loaded_entry_id = entry_id
        self._loaded_entry_snapshot = self._entry_form_snapshot()

    @on(DataTable.RowSelected, "#personas-dict-entries-table")
    def _row_selected(self, event: DataTable.RowSelected) -> None:
        event.stop()
        self._fill_form_from_entry(str(event.row_key.value))
        self._sync_entry_action_buttons()

    @on(DataTable.RowHighlighted, "#personas-dict-entries-table")
    def _row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        # Arrow-key navigation only fires RowHighlighted (not RowSelected), so
        # without this the form silently keeps stale values from a prior row
        # while selected_entry_id tracks the cursor - Update would then save
        # the wrong entry's old form data onto the newly-highlighted entry.
        # This also fires on the programmatic cursor moves update_entries
        # triggers on reload, which is fine: it refreshes from the fresh list.
        event.stop()
        if event.row_key is not None and event.row_key.value is not None:
            self._fill_form_from_entry(str(event.row_key.value))
        self._sync_entry_action_buttons()

    @on(DataTable.RowSelected, "#personas-dict-versions-table")
    @on(DataTable.RowHighlighted, "#personas-dict-versions-table")
    def _version_row_changed(self, event: Message) -> None:
        event.stop()
        self._sync_version_action_buttons()

    @on(DataTable.RowSelected, "#personas-dict-attachments-table")
    @on(DataTable.RowHighlighted, "#personas-dict-attachments-table")
    def _attachment_row_changed(self, event: Message) -> None:
        event.stop()
        self._sync_attachment_action_buttons()

    @on(OptionList.OptionSelected, "#personas-dict-validation")
    def _validation_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        if not 0 <= event.option_index < len(self._validation_findings):
            return  # stale click during a recompute (findings/options briefly out of sync)
        entry_id = str(self._validation_findings[event.option_index].entry_id)
        ids = self.entry_ids_in_order()
        if entry_id in ids:
            table = self.query_one("#personas-dict-entries-table", DataTable)
            table.move_cursor(row=ids.index(entry_id))
            self._fill_form_from_entry(entry_id)

    @on(Button.Pressed, "#personas-dict-entry-add")
    def _add_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        payload = self.form_payload()
        if payload is not None:
            self.post_message(DictionaryEntryAddRequested(payload))

    @on(Button.Pressed, "#personas-dict-entry-update")
    def _update_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        entry_id = self.selected_entry_id
        if entry_id is None:
            self.query_one("#personas-dict-entry-error", Static).update(
                "Select an entry row first."
            )
            return
        payload = self.form_payload()
        if payload is not None:
            self.post_message(DictionaryEntryUpdateRequested(entry_id, payload))

    @on(Button.Pressed, "#personas-dict-entry-delete")
    def _delete_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        entry_id = self.selected_entry_id
        if entry_id is None:
            self.query_one("#personas-dict-entry-error", Static).update(
                "Select an entry row first."
            )
            return
        self.post_message(DictionaryEntryDeleteRequested(entry_id))

    def _post_reorder(self, offset: int) -> None:
        entry_id = self.selected_entry_id
        ids = self.entry_ids_in_order()
        if entry_id is None or entry_id not in ids:
            self.query_one("#personas-dict-entry-error", Static).update(
                "Select an entry row first."
            )
            return
        index = ids.index(entry_id)
        target = index + offset
        if not 0 <= target < len(ids):
            return
        ids[index], ids[target] = ids[target], ids[index]
        self.post_message(DictionaryEntriesReorderRequested(ids))

    @on(Button.Pressed, "#personas-dict-entry-up")
    def _up_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self._post_reorder(-1)

    @on(Button.Pressed, "#personas-dict-entry-down")
    def _down_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self._post_reorder(1)

    @on(Button.Pressed, "#personas-dict-settings-save")
    def _settings_save_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.post_message(
            DictionarySettingsSaveRequested(
                self.settings_payload(), submitted_snapshot=self._settings_snapshot()
            )
        )

    def validation_counts(self) -> tuple[int, int]:
        """Return ``(valid_count, invalid_count)`` for the loaded entries."""
        invalid_ids = {str(finding.entry_id) for finding in self._validation_findings}
        invalid_count = len(invalid_ids)
        valid_count = max(0, len(self._entries) - invalid_count)
        return valid_count, invalid_count

    def discard_unsaved_settings(self) -> None:
        """Restore the Settings tab controls from the last loaded snapshot."""
        if self._loaded_settings is None:
            return
        snap = self._loaded_settings
        self.query_one("#personas-dict-name", Input).value = str(snap.get("name") or "")
        self.query_one("#personas-dict-description", TextArea).text = str(
            snap.get("description") or ""
        )
        strategy = str(snap.get("strategy") or "sorted_evenly")
        if strategy in STRATEGIES:
            self.query_one("#personas-dict-strategy", Select).value = strategy
        self.query_one("#personas-dict-max-tokens", Input).value = str(
            snap.get("max_tokens") or "1000"
        )
        self.query_one("#personas-dict-enabled", Switch).value = bool(
            snap.get("enabled", True)
        )
        self._sync_dirty_state()

    @on(Button.Pressed, "#personas-dict-settings-discard")
    def _settings_discard_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if self._loaded_settings is None:
            return
        self.discard_unsaved_settings()
        self.set_status("Settings changes discarded.")

    @on(Button.Pressed, "#personas-dict-export-json")
    def _export_json_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.post_message(DictionaryExportRequested("json"))

    @on(Button.Pressed, "#personas-dict-export-md")
    def _export_markdown_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.post_message(DictionaryExportRequested("markdown"))

    @on(Button.Pressed, "#personas-dict-version-view")
    def _version_view_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        revision = self._selected_revision()
        if revision is not None:
            self.post_message(DictionaryVersionViewRequested(revision))

    @on(Button.Pressed, "#personas-dict-version-revert")
    def _version_revert_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        revision = self._selected_revision()
        if revision is not None:
            self.post_message(DictionaryVersionRevertRequested(revision))

    @on(Button.Pressed, "#personas-dict-attach-add")
    def _attach_add(self, event: Button.Pressed) -> None:
        event.stop()
        self.post_message(DictionaryAttachRequested())

    @on(Button.Pressed, "#personas-dict-attach-detach")
    def _attach_detach(self, event: Button.Pressed) -> None:
        event.stop()
        conversation_id = self._selected_attachment_id()
        if conversation_id is not None:
            self.post_message(DictionaryDetachRequested(conversation_id))

    def _sync_dirty_state(self) -> None:
        """Recompute dirty state and post ``DictionarySettingsEdited`` on transitions.

        Shared by user-driven field edits (``_settings_edited``) and
        externally-applied changes (``apply_enabled``) so both post exactly
        once per True/False transition instead of re-announcing a state the
        screen already knows about.
        """
        if self._loaded_settings is None:
            return  # nothing loaded yet - mount-time Changed noise
        is_dirty = self.has_unsaved_settings
        self._sync_discard_button()
        if is_dirty != self._last_dirty_sent:
            self._last_dirty_sent = is_dirty
            self.post_message(DictionarySettingsEdited(is_dirty))

    @on(Input.Changed, "#personas-dict-name")
    @on(Input.Changed, "#personas-dict-max-tokens")
    @on(TextArea.Changed, "#personas-dict-description")
    @on(Select.Changed, "#personas-dict-strategy")
    @on(Switch.Changed, "#personas-dict-enabled")
    def _settings_edited(self, event: Message) -> None:
        self._sync_dirty_state()


__all__ = [
    "DictionaryAttachRequested",
    "DictionaryDetachRequested",
    "DictionaryEntriesReorderRequested",
    "DictionaryEntryAddRequested",
    "DictionaryEntryDeleteRequested",
    "DictionaryEntryUpdateRequested",
    "DictionaryExportRequested",
    "DictionarySettingsEdited",
    "DictionarySettingsSaveRequested",
    "DictionaryVersionRevertRequested",
    "DictionaryVersionViewRequested",
    "PersonasDictionaryDetailWidget",
]
