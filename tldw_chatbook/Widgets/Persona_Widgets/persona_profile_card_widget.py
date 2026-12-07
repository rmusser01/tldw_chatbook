"""Read-only persona profile view for the Personas workbench.

Styled to match ``PersonasCharacterCardWidget``: labeled inline rows
("Name: x"), empty rows hidden, and the Edit action in a bottom
``.ds-toolbar`` using the shared flat button vocabulary.
"""

from __future__ import annotations

from typing import Any, Dict

from textual import on
from textual.app import ComposeResult
from textual.containers import Container, Horizontal, VerticalScroll
from textual.widgets import Button, Static

from .personas_pane_messages import EditPersonaProfileRequested


class PersonaProfileCardWidget(Container):
    """Read-only persona profile card with an Edit action."""

    # Structure only: colors come from the app stylesheet ($ds-* tokens do not
    # resolve in bare-App harnesses, so BUNDLED_CSS must not reference them).
    BUNDLED_CSS = """
    PersonaProfileCardWidget {
        width: 100%;
        height: 100%;
    }

    PersonaProfileCardWidget #personas-card-body {
        height: 1fr;
        display: none;
    }

    PersonaProfileCardWidget .ds-field-row {
        height: auto;
    }

    PersonaProfileCardWidget .ds-toolbar {
        height: 1;
        min-height: 1;
    }

    PersonaProfileCardWidget .ds-toolbar Button {
        width: auto;
        min-width: 0;
        height: 1;
        min-height: 1;
        padding: 0 1;
        border: none;
        margin-right: 1;
    }
    """

    #: Human-readable labels for persisted ``PersonaMode`` enum values (RP-27/RP-34).
    _MODE_LABELS: dict[str, str] = {
        "session_scoped": "Session only",
        "persistent_scoped": "Persistent across sessions",
    }

    #: (label, value-Static id) pairs, each rendered as ONE Static with the
    #: label inline ("Name: Archivist"), matching the character card.
    _FIELD_ROWS: tuple[tuple[str, str], ...] = (
        ("Name", "personas-card-name"),
        ("Description", "personas-card-description"),
        ("Personality traits", "personas-card-personality-traits"),
        ("System prompt", "personas-card-system-prompt"),
        ("Mode", "personas-card-mode"),
        ("Status", "personas-card-status"),
    )

    def __init__(self, **kwargs) -> None:
        kwargs.setdefault("id", "ccp-persona-card-view")
        super().__init__(**kwargs)
        self._persona_id: str | None = None

    def compose(self) -> ComposeResult:
        yield Static("Persona Profile", classes="destination-section")
        yield Static(
            "No persona loaded. Select one from the library.",
            id="personas-card-empty",
        )
        body = VerticalScroll(id="personas-card-body")
        body.display = False
        with body:
            # markup=False: these Statics render profile content, which must
            # display literally (an unmatched [/tag] would raise MarkupError at
            # render time with markup enabled).
            for _label, dom_id in self._FIELD_ROWS:
                yield Static("", id=dom_id, classes="ds-field-row", markup=False)
        with Horizontal(classes="ds-toolbar"):
            yield Button(
                "Edit",
                id="personas-card-edit",
                disabled=True,
                classes="console-action-secondary",
                tooltip="Select a persona to edit.",
            )

    def show_persona(self, data: Dict[str, Any]) -> None:
        record = dict(data or {})
        has_record = bool(record)
        self._persona_id = str(record.get("id", "")) or None
        raw_mode = str(record.get("mode") or "session_scoped")
        mode_display = self._MODE_LABELS.get(raw_mode, raw_mode) if has_record else ""
        status_display = (
            ("Enabled" if bool(record.get("is_active", True)) else "Disabled")
            if has_record
            else ""
        )
        values = {
            "personas-card-name": str(record.get("name", "") or "Unnamed")
            if has_record
            else "",
            "personas-card-description": str(record.get("description", "") or ""),
            "personas-card-personality-traits": str(
                record.get("personality_traits", "") or ""
            ),
            "personas-card-system-prompt": str(record.get("system_prompt", "") or ""),
            "personas-card-mode": mode_display,
            "personas-card-status": status_display,
        }
        for label, dom_id in self._FIELD_ROWS:
            widget = self.query_one(f"#{dom_id}", Static)
            value = values[dom_id]
            # Empty rows are hidden outright - a bare "Label:" line is noise,
            # not information (same rule as the character card).
            widget.display = bool(value)
            widget.update(f"{label}: {value}" if value else f"{label}:")
        self.query_one("#personas-card-empty").display = not has_record
        self.query_one("#personas-card-body").display = has_record
        edit_button = self.query_one("#personas-card-edit", Button)
        edit_button.disabled = self._persona_id is None
        edit_button.tooltip = (
            "Select a persona to edit."
            if not has_record
            else (
                None
                if self._persona_id is not None
                else "This persona has no saved record to edit."
            )
        )

    @on(Button.Pressed, "#personas-card-edit")
    def _edit_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if self._persona_id is not None:
            self.post_message(EditPersonaProfileRequested(self._persona_id))


__all__ = ["PersonaProfileCardWidget"]
