"""Portable Local Studio outputs: list, open and create the synced snapshots."""

import asyncio
import sqlite3
from typing import TYPE_CHECKING

from rich.text import Text
from textual import on, work
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.css.query import NoMatches
from textual.widgets import Button, Select, Static

from ...Research_Workspace import (
    ResearchRequestContext,
    ResearchWorkspaceController,
    WorkspaceDataSource,
)
from ...Workspaces.registry_service import LocalWorkspaceRegistryService

if TYPE_CHECKING:
    from ...Workspaces.research_studio import ResearchStudioStore

_PAGE_SIZE = 12


class ResearchSavedOutputsSection(Vertical):
    """List one page of saved outputs. Draft bodies belong to the modal editor."""

    def compose(self) -> ComposeResult:
        self._controller: ResearchWorkspaceController | None = None
        self._store: ResearchStudioStore | None = None
        self._capture: ResearchRequestContext | None = None
        self._offset = 0
        yield Static(
            "Portable outputs",
            id="research-studio-portable-heading",
            classes="research-pane-title",
        )
        yield Static(
            "Choose a local workspace to open saved outputs.",
            id="research-studio-summary",
            markup=False,
        )
        yield Select(
            [],
            prompt="Choose a saved output",
            disabled=True,
            id="research-studio-list",
            compact=True,
        )
        with Horizontal(classes="research-studio-toolbar h-1"):
            yield Button(
                "New output", id="research-studio-new", disabled=True, compact=True
            )
            yield Button("Open", id="research-studio-open", disabled=True, compact=True)
            yield Button(
                "Refresh", id="research-studio-refresh", disabled=True, compact=True
            )
        with Horizontal(
            id="research-studio-pager", classes="research-studio-toolbar h-1"
        ):
            yield Button(
                "Previous", id="research-studio-list-previous", disabled=True, compact=True
            )
            yield Button("Next", id="research-studio-list-next", disabled=True, compact=True)

    def sync_workspace(
        self,
        controller: ResearchWorkspaceController | None,
        registry: LocalWorkspaceRegistryService | None = None,
    ) -> None:
        """Clear prior content immediately, including on server selection."""
        self._controller = controller
        self._store = None
        self._capture = None
        if (
            controller
            and controller.selected_ref
            and controller.selected_data_source is WorkspaceDataSource.LOCAL
            and isinstance(registry, LocalWorkspaceRegistryService)
        ):
            from ...Workspaces.research_studio import ResearchStudioStore

            self._store = ResearchStudioStore(registry)
            self._capture = controller.capture_request()
        self._refresh(0)

    def _current(self, capture: ResearchRequestContext) -> bool:
        return (
            self.is_mounted
            and self.is_attached
            and self.is_parent_active
            # A worker can finish after child teardown while the region still reports mounted.
            and bool(self.query("#research-studio-list"))
            and self._capture is capture
            and self._controller is not None
            and self._controller.is_current_request(capture)
        )

    def _refresh(self, offset: int, selected: str | None = None) -> None:
        self._offset = offset
        picker = self.query_one("#research-studio-list", Select)
        picker.set_options([])
        picker.disabled = True
        self.query_one("#research-studio-new").disabled = True
        self.query_one("#research-studio-open").disabled = True
        self.query_one("#research-studio-refresh").disabled = self._store is None
        self.query_one("#research-studio-pager").display = False
        status = self.query_one("#research-studio-summary", Static)
        if not self._store or self._capture is None or not self._current(self._capture):
            status.update("Choose a local workspace to open saved outputs.")
            return
        status.update("Loading saved outputs…")
        self._read(self._store, self._capture, offset, selected)

    @work(group="research-studio-list", exclusive=True)
    async def _read(
        self,
        store: "ResearchStudioStore",
        capture: ResearchRequestContext,
        offset: int,
        selected: str | None,
    ) -> None:
        try:
            rows, total = await asyncio.to_thread(
                store.list, capture.ref.workspace_id, offset=offset, limit=_PAGE_SIZE
            )
        except (ValueError, OSError, sqlite3.Error, RuntimeError):
            if self._current(capture):
                for status in self.query("#research-studio-summary").results(Static):
                    status.update(
                        "Saved outputs unavailable. Choose a named local workspace or refresh."
                    )
            return
        if not self._current(capture):
            return
        if not rows and offset:
            self._refresh(max(0, offset - _PAGE_SIZE))
            return
        try:
            self._show_rows(rows, total, offset, selected)
        except NoMatches:
            # The region still reports mounted while its children are being removed.
            return

    def _show_rows(self, rows, total: int, offset: int, selected: str | None) -> None:
        from .studio_editor import OUTPUT_LABELS

        picker = self.query_one("#research-studio-list", Select)
        picker.set_options(
            (Text(f"{OUTPUT_LABELS[row.artifact_type]} · {row.title[:90]}"), row.id)
            for row in rows
        )
        if selected and any(row.id == selected for row in rows):
            picker.value = selected
        picker.disabled = not rows
        self.query_one("#research-studio-new").disabled = False
        self.query_one("#research-studio-pager").display = total > _PAGE_SIZE
        self.query_one("#research-studio-list-previous").disabled = not offset
        self.query_one("#research-studio-list-next").disabled = offset + len(rows) >= total
        self.query_one("#research-studio-summary", Static).update(
            f"Saved outputs {offset + 1}–{offset + len(rows)} of {total}"
            if rows
            else "Generate a draft on device or paste a new output."
        )

    @on(Select.Changed, "#research-studio-list")
    def select_output(self, event: Select.Changed) -> None:
        event.stop()
        self.query_one("#research-studio-open").disabled = (
            event.select.disabled or event.select.value is Select.NULL
        )

    @on(Button.Pressed, "#research-studio-refresh")
    @on(Button.Pressed, "#research-studio-list-previous")
    @on(Button.Pressed, "#research-studio-list-next")
    def page_outputs(self, event: Button.Pressed) -> None:
        event.stop()
        delta = {"research-studio-list-previous": -1, "research-studio-list-next": 1}.get(
            event.button.id, 0
        )
        self._refresh(max(0, self._offset + delta * _PAGE_SIZE))

    @on(Button.Pressed, "#research-studio-new")
    @on(Button.Pressed, "#research-studio-open")
    async def open_editor(self, event: Button.Pressed) -> None:
        event.stop()
        store, controller, capture = self._store, self._controller, self._capture
        if not store or not controller or not capture or not self._current(capture):
            return
        saved = None
        if event.button.id == "research-studio-open":
            selected = self.query_one("#research-studio-list", Select).value
            if not isinstance(selected, str):
                return
            try:
                saved = await asyncio.to_thread(
                    store.get, capture.ref.workspace_id, selected
                )
            except (ValueError, OSError, sqlite3.Error, RuntimeError):
                self.notify(
                    "Could not open output. Refresh Studio.", severity="warning"
                )
                return
            if saved is None:
                self.notify("Output was removed. Refresh Studio.", severity="warning")
                return
        if not self._current(capture):
            return

        def finished(result: str | None) -> None:
            if result is not None and self._current(capture):
                self._refresh(0 if result else self._offset, result)
                self.notify(
                    "Output saved in Studio."
                    if result
                    else "Output removed from Studio."
                )

        from .studio_editor import StudioEditor

        self.app.push_screen(StudioEditor(controller, store, saved), callback=finished)
