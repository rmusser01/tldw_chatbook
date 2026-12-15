"""Working owner links and responsive pane modes for Research Workspace."""

from __future__ import annotations

from typing import Any, Literal

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal
from textual.message import Message
from textual.widgets import Button, Select, Static

from ...Research_Workspace import QualifiedWorkspaceRef, ResearchWorkspaceSummary
from ..Navigation.main_navigation import NavigateToScreen


class ResearchWorkspaceMenu(Horizontal):
    """Switch named local workspaces without changing the active Console."""

    def compose(self) -> ComposeResult:
        yield Static(
            "No research workspace selected.",
            id="research-workspace-selection",
            markup=False,
        )
        picker = Select(
            [],
            id="research-workspace-picker",
            prompt="Choose a workspace",
            tooltip="Switch the local Research workspace",
            classes="w-fill h-1",
            compact=True,
        )
        picker.display = False
        yield picker
        yield Button(
            "Manage Workspaces...",
            id="research-manage-workspaces",
            tooltip="Open Settings workspace management.",
            compact=True,
        )

    def sync_choices(
        self,
        choices: tuple[ResearchWorkspaceSummary, ...] = (),
        selected: QualifiedWorkspaceRef | None = None,
    ) -> None:
        """Keep the current name visible until the owner switch succeeds."""
        picker = self.query_one(Select)
        with picker.prevent(Select.Changed):
            picker.set_options((Text(row.name), row.ref) for row in choices)
            if selected is not None:
                picker.value = selected
        picker.display = len(choices) > 1
        self.query_one("#research-workspace-selection").display = not picker.display

    @on(Button.Pressed, "#research-manage-workspaces")
    def open_workspace_owner(self, event: Button.Pressed) -> None:
        event.stop()
        self.post_message(NavigateToScreen("settings", {"category": "workspaces"}))


ResearchPaneName = Literal["sources", "chat", "studio"]


class ResearchPaneModeStrip(Horizontal):
    """Sources/Chat/Studio selector shown at medium and narrow widths."""

    class Selected(Message):
        """Request that one pane become visible."""

        def __init__(self, pane: ResearchPaneName) -> None:
            super().__init__()
            self.pane = pane

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.visible_panes: tuple[ResearchPaneName, ...] = ("chat",)

    def compose(self) -> ComposeResult:
        for pane, label in (
            ("sources", "Sources"),
            ("chat", "Chat"),
            ("studio", "Studio"),
        ):
            yield Button(
                label,
                id=f"research-pane-mode-{pane}",
                classes="research-pane-mode-button",
                tooltip=f"Show {pane.title()} pane",
                compact=True,
            )

    def sync_visible_panes(self, visible_panes: tuple[ResearchPaneName, ...]) -> None:
        """Paint active pane modes without remounting their buttons."""
        self.visible_panes = visible_panes
        for pane in ("sources", "chat", "studio"):
            button = self.query_one(f"#research-pane-mode-{pane}", Button)
            button.set_class(pane in visible_panes, "is-active")

    @on(Button.Pressed, ".research-pane-mode-button")
    def select_pane(self, event: Button.Pressed) -> None:
        event.stop()
        pane = str(event.button.id or "").removeprefix("research-pane-mode-")
        if pane in {"sources", "chat", "studio"}:
            self.post_message(self.Selected(pane))  # type: ignore[arg-type]
