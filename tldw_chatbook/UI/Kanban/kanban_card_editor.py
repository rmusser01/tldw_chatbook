"""Edit one Kanban card: title, description, priority, persona and workspace.

TASK-43782. The assignment lives in the card's ``metadata`` under four
``assigned_*`` keys, so no schema change is needed; every other metadata key
is preserved on save. A module of its own because the board screen is pinned
by the screen size ratchet and a five-field form belongs with its own tests.
"""

from __future__ import annotations

import json
from typing import Any

from textual import events
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Label, Select, Static, TextArea

from tldw_chatbook.UI.Kanban.board_models import CardView
from tldw_chatbook.Widgets.modal_dismissal import SafeModalDismissMixin

#: Sentinel for "no assignment / leave the priority alone" in a ``Select``.
_NONE = "__none__"

PRIORITIES: tuple[str, ...] = ("low", "medium", "high", "urgent")


def parse_metadata(raw: Any) -> dict[str, Any]:
    """The card's metadata as a dict, whatever shape the store handed back."""
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {}
        return dict(parsed) if isinstance(parsed, dict) else {}
    return {}


def merge_assignment(
    metadata: dict[str, Any],
    *,
    persona: tuple[str, str] | None,
    workspace: tuple[str, str] | None,
) -> dict[str, Any]:
    """``metadata`` with the four ``assigned_*`` keys set or cleared.

    ``persona`` and ``workspace`` are ``(id, name)`` pairs, or ``None`` to
    unassign. Keys not named here are carried through untouched.
    """
    merged = dict(metadata)
    for prefix, pair in (("persona", persona), ("workspace", workspace)):
        for suffix in ("id", "name"):
            merged.pop(f"assigned_{prefix}_{suffix}", None)
        if pair is not None:
            merged[f"assigned_{prefix}_id"] = pair[0]
            merged[f"assigned_{prefix}_name"] = pair[1]
    return merged


def persona_options(persona_service: Any) -> list[tuple[str, str]]:
    """``(label, value)`` rows for every local persona, newest first."""
    if persona_service is None:
        return []
    # One page is 100; a user with more personas than that can be paged later.
    rows = persona_service.list_persona_profiles() or []
    return [
        (str(row["name"]), str(row["id"]))
        for row in rows
        if isinstance(row, dict) and row.get("id") and row.get("name")
    ]


def workspace_options(registry: Any) -> list[tuple[str, str]]:
    """``(label, value)`` rows for every unarchived explicit workspace."""
    if registry is None:
        return []
    return [
        (str(record.name), str(record.workspace_id))
        for record in registry.list_workspaces()
        if getattr(record, "name", None) and getattr(record, "workspace_id", None)
    ]


def _with_missing(
    options: list[tuple[str, str]], stored_id: str | None, stored_name: str | None
) -> list[tuple[str, str]]:
    """Keep a stored id selectable when its persona or workspace no longer exists.

    Textual's ``Select`` raises on a ``value`` that is not among its options,
    so a card whose assignee was deleted must still find its id in the list.
    """
    if stored_id and not any(value == stored_id for _, value in options):
        options.append((f"(missing) {stored_name or stored_id}", stored_id))
    return options


class EditCardModal(SafeModalDismissMixin, ModalScreen[dict[str, Any] | None]):
    """Edit a card; Save dismisses with the ``update_card`` payload, or ``None``.

    ``ctrl+s`` is the editor Save key here, as in every editor (ADR-299,
    the 2026-10-03 refinement): this is an editing form with a visible
    Save button, the key performs that button's action, and a refused save
    says why.
    """

    SAFE_MODAL_CONTENT = "#kanban-edit-card-dialog"
    BINDINGS = (
        Binding("escape", "request_safe_cancel", "Close"),
        Binding("ctrl+s", "save", "Save", priority=True, show=False),
    )

    def __init__(
        self,
        card: CardView,
        *,
        personas: list[tuple[str, str]],
        workspaces: list[tuple[str, str]],
    ) -> None:
        super().__init__()
        self.card = card
        self._personas = _with_missing(personas, card.assigned_persona_id, card.assigned_persona_name)
        self._workspaces = _with_missing(
            workspaces, card.assigned_workspace_id, card.assigned_workspace_name
        )

    def compose(self) -> ComposeResult:
        with Vertical(id="kanban-edit-card-dialog", classes="ds-panel"):
            yield Static(f"Edit {self.card.display_id}", classes="dialog-title", markup=False)
            yield Static("ctrl+s saves · esc closes", classes="dialog-subtitle", markup=False)
            yield Label("Title", classes="form-label")
            yield Input(value=self.card.title, id="kanban-edit-card-title", classes="form-input")
            yield Label("Description", classes="form-label")
            yield TextArea(self.card.description, id="kanban-edit-card-description", classes="form-textarea")
            yield Label("Priority", classes="form-label")
            yield Select(
                [("(unchanged)", _NONE), *((level, level) for level in PRIORITIES)],
                value=self.card.priority if self.card.priority in PRIORITIES else _NONE,
                allow_blank=False,
                id="kanban-edit-card-priority",
                classes="form-select",
            )
            yield Label("Assigned persona", classes="form-label")
            yield Select(
                [("(unassigned)", _NONE), *self._personas],
                value=self.card.assigned_persona_id or _NONE,
                allow_blank=False,
                id="kanban-edit-card-persona",
                classes="form-select",
            )
            yield Label("Workspace", classes="form-label")
            yield Select(
                [("(none)", _NONE), *self._workspaces],
                value=self.card.assigned_workspace_id or _NONE,
                allow_blank=False,
                id="kanban-edit-card-workspace",
                classes="form-select",
            )
            with Horizontal(classes="form-actions button-group button-group-right"):
                yield Button("Cancel", id="kanban-edit-card-cancel")
                yield Button("Save", id="kanban-edit-card-save", variant="primary")

    def action_save(self) -> None:
        """``ctrl+s``: the same action as the Save button."""
        self._save()

    def on_key(self, event: events.Key) -> None:
        # A save refused by the priority binding above must not also reach the
        # focused field as typed text.
        if event.key == "ctrl+s":
            event.stop()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if event.button.id == "kanban-edit-card-save":
            self._save()
        elif event.button.id == "kanban-edit-card-cancel":
            self.dismiss_safe_once(None)

    def _save(self) -> None:
        title = self.query_one("#kanban-edit-card-title", Input).value.strip()
        if not title:
            self.notify("A card needs a title", severity="warning", markup=False)
            return
        priority = self.query_one("#kanban-edit-card-priority", Select).value
        persona = self._selected("#kanban-edit-card-persona", self._personas)
        workspace = self._selected("#kanban-edit-card-workspace", self._workspaces)
        payload: dict[str, Any] = {
            "title": title,
            "description": self.query_one("#kanban-edit-card-description", TextArea).text,
            "metadata": merge_assignment(
                dict(self.card.metadata), persona=persona, workspace=workspace
            ),
            # The board loaded this version; refuse to overwrite a change made since.
            "expected_version": self.card.version,
        }
        # The store keeps the current priority when it is sent as null, so a
        # priority can be changed here but not cleared.
        if isinstance(priority, str) and priority in PRIORITIES:
            payload["priority"] = priority
        self.dismiss_safe_once(payload)

    def _selected(
        self, selector: str, options: list[tuple[str, str]]
    ) -> tuple[str, str] | None:
        value = self.query_one(selector, Select).value
        if not isinstance(value, str) or value == _NONE:
            return None
        name = next((label for label, candidate in options if candidate == value), value)
        # The "(missing) " prefix is display only; never store it as the name.
        return value, name.removeprefix("(missing) ")


def card_view(card: dict[str, Any], *, status: str, list_id: int) -> CardView:
    """Map one store row onto the board's ``CardView``."""
    metadata = parse_metadata(card.get("metadata"))
    return CardView(
        id=int(card["id"]),
        list_id=int(card.get("list_id") or list_id),
        title=str(card.get("title") or ""),
        status=status,
        description=str(card.get("description") or ""),
        priority=card.get("priority"),
        due_date=card.get("due_date"),
        updated_at=card.get("updated_at"),
        assigned_persona_id=metadata.get("assigned_persona_id"),
        assigned_persona_name=metadata.get("assigned_persona_name"),
        assigned_workspace_id=metadata.get("assigned_workspace_id"),
        assigned_workspace_name=metadata.get("assigned_workspace_name"),
        metadata=metadata,
        version=card.get("version"),
    )
