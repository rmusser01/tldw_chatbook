"""Concrete Artifacts consumer of Library's retained adaptive reader."""

from __future__ import annotations

from typing import TYPE_CHECKING

from textual import on
from textual.events import DescendantFocus, Key
from textual.widgets import Input, Select

from ..workbench_focus import WorkbenchPaneTarget
from .library_adaptive_reader_shell import (
    AdaptiveReaderShellResized,
    LibraryAdaptiveReaderShell,
    PaneToggleRequested,
)
from .library_artifacts_widgets import ArtifactItems, ArtifactWork
from .library_rail import LIBRARY_RAIL_FOCUS_TARGET

if TYPE_CHECKING:
    from ...UI.Library_Modules.library_artifacts_controller import (
        LibraryArtifactsController,
    )
    from .library_rail import LibraryRail


class LibraryArtifactsReaderShell(LibraryAdaptiveReaderShell):
    @property
    def hide_zero_width_work(self) -> bool:  # type: ignore[override]
        """Hide the zero-width reader only while there is nothing to reveal.

        TASK-38981: focusing a zero-width reader control reveals the reader
        (``reveal_focused_reader``, F6), so with an artifact selected it stays
        displayed. TASK-39062: with none selected, ``focus_reader`` reveals
        nothing, and Tab from the list walked controls painted at -1 to -21
        cells; then the reader hides like every other destination's.
        """
        return self.controller.selected is None

    def __init__(
        self, library: LibraryRail, controller: LibraryArtifactsController
    ) -> None:
        self.controller = controller
        super().__init__(
            library,
            ArtifactItems(controller, id="library-canvas"),
            ArtifactWork(controller, id="library-artifacts-work"),
            controller.layout,
            id_prefix="library-artifacts",
            library_label="Library",
            items_label="Items",
            id="library-artifacts-reader-shell",
        )

    def workbench_focus_targets(self) -> tuple[WorkbenchPaneTarget, ...]:
        """Cycle Library, Items and reader, using grips for collapsed panes."""
        targets = (
            LIBRARY_RAIL_FOCUS_TARGET
            if self.library.display
            else WorkbenchPaneTarget(
                "library-artifacts-library-grip", ("library-artifacts-library-grip",)
            ),
            WorkbenchPaneTarget("library-canvas", ("library-artifacts-list",))
            if self.items.display
            else WorkbenchPaneTarget(
                "library-artifacts-items-grip", ("library-artifacts-items-grip",)
            ),
        )
        if self.controller.selected is not None or self.controller.layout.reader_width:
            targets += (
                WorkbenchPaneTarget(
                    "library-artifacts-work", ("library-artifacts-body",)
                ),
            )
        return targets

    @on(DescendantFocus)
    def reveal_focused_reader(self, event: DescendantFocus) -> None:
        widget = event.widget
        if self.app.focused is not widget:
            return
        if widget.id == "library-artifacts-body":
            if (
                not self.controller.reader_open
                or self.controller.layout.priority_pane is not None
            ):
                self.controller.focus_reader(request_focus=False)
        elif self.work in widget.ancestors and self.controller.layout.reader_width == 0:
            # TASK-38981 re-review: Tab also reaches the zero-width reader's own
            # controls (Back, Preview, Details); landing on one reveals it too.
            self.controller.focus_reader(request_focus=False)

    def on_mount(self) -> None:
        self.call_after_refresh(self.controller.attach, self)

    @on(AdaptiveReaderShellResized)
    def resized(self, event: AdaptiveReaderShellResized) -> None:
        event.stop()
        self.controller.resize()

    @on(PaneToggleRequested)
    def toggle(self, event: PaneToggleRequested) -> None:
        event.stop()
        self.controller.toggle_pane(event.pane)

    def on_key(self, event: Key) -> None:
        if event.key == "escape":
            # Editable fields and expanded selectors get first refusal.
            focused = self.app.focused
            if isinstance(focused, Select) and focused.expanded:
                return
            if isinstance(focused, Input) and focused.value:
                # LIB-10: Escape clears a non-empty search box first.
                focused.value = ""
                event.stop()
                event.prevent_default()
                return
            if self.controller.demo_consent is not None:
                event.stop()
                event.prevent_default()
                self.controller.action("demo-cancel")
                return
            # LIB-10: step Work -> Items, then propagate from Items so
            # LibraryScreen's narrow 60x24 return binding can fire.
            in_work = focused is not None and self.work in focused.ancestors_with_self
            if in_work or not self.items.display:
                event.stop()
                event.prevent_default()
                self.controller.focus_items()
                return
            return
        elif event.key == "/" and not isinstance(self.app.focused, Input):
            event.stop()
            event.prevent_default()
            self.controller.focus_items(search=True)

    def sync(self) -> None:
        self.items.sync()
        self.work.sync()
        # TASK-39062: a selection change can flip ``hide_zero_width_work``, so
        # re-apply the layout (in place; it only moves focus out of a pane it
        # hides, or back into one it shows when the list is closed).
        if self._applied_layout is not None:
            self.sync_layout(self._applied_layout)
