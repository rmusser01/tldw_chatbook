"""Library search evidence: opening it, one way back, and the footer's words.

The return reuses the search still held by this Library screen; it never
runs a query or keeps a copy of one (ADR-432).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from textual import on
from textual.widgets import Button, Input

from ...Library.library_rag_state import library_rag_enter_label
from ...Library.library_shell_state import (
    LIBRARY_ROW_BROWSE_CONVERSATIONS,
    LIBRARY_ROW_BROWSE_MEDIA,
    LIBRARY_ROW_BROWSE_NOTES,
    LIBRARY_ROW_BROWSE_PROMPTS,
    LIBRARY_ROW_BROWSE_SEARCH,
)
from ...Widgets.workbench_focus import WorkbenchPaneTarget
from .screen_support_types import LibraryEntryReconcileResult

if TYPE_CHECKING:
    from ..Screens.library_screen import LibraryScreen


#: Where each ``_open_library_item_by_id`` source type lands.
_SOURCE_ROWS = {
    "conversations": LIBRARY_ROW_BROWSE_CONVERSATIONS,
    "media": LIBRARY_ROW_BROWSE_MEDIA,
    "notes": LIBRARY_ROW_BROWSE_NOTES,
    "prompt": LIBRARY_ROW_BROWSE_PROMPTS,
}
_RETURN_ENTER_LABEL = "return to results"


@dataclass(frozen=True)
class EvidenceReturn:
    """An origin reference, never a copy of a query, answer or source body."""

    authority: tuple[object, ...]
    result_id: str
    index: int
    scroll_y: float
    generation: int

    def restore(self, screen: LibraryScreen) -> None:
        """Restore focus only if the same search and evidence still exist."""
        if (
            screen._library_selected_row_id != LIBRARY_ROW_BROWSE_SEARCH
            or screen._library_navigation_context_generation != self.generation + 1
            or screen._library_screen_suspended
            or screen._library_onboarding_admission_key(self.authority[4])
            != self.authority
        ):
            return
        panels = screen.query("#library-search-rag-panel")
        if not panels:
            return
        panel = panels.first()
        rows = screen._library_rag_panel_state().results
        index = self.index
        if index >= len(rows) or rows[index].result_id != self.result_id:
            index = next(
                (i for i, row in enumerate(rows) if row.result_id == self.result_id),
                -1,
            )
        cards = panel.query(f"#library-rag-result-card-{index}") if index >= 0 else ()
        if not cards:
            screen.notify(
                "Evidence no longer in results. Check sources.", severity="warning"
            )
            screen._focus_library_control("#library-rag-query-input")
            return
        card = cards.first()
        screen.set_focus(card, scroll_visible=False)
        panel.scroll_to(y=self.scroll_y, animate=False, immediate=True)
        card.scroll_visible(animate=False, immediate=True)


class _ReturnButton(Button):
    """The one "Return to results" control; its owner does the work."""

    def __init__(self, owner: EvidenceReturns) -> None:
        super().__init__(
            "Return to results",
            id="library-return-results",
            compact=True,
            tooltip="Go back to the search result you opened this from.",
        )
        self._owner = owner
        # The same button survives a fast round trip, and a previous press's
        # active animation would silently swallow the next click.
        self.active_effect_duration = 0
        self.display = owner.is_current

    def allow_focus(self) -> bool:
        """Refuse focus while withdrawn: a recompose restores it here by id."""
        return self.display and super().allow_focus()

    def on_focus(self) -> None:
        """Hold focus however it came: F6 sets no mark, and a repaint moved it."""
        self._owner.screen._library_input_focus = self

    @on(Button.Pressed)
    def _go_back(self, event: Button.Pressed) -> None:
        event.stop()
        # On the screen's own queue, like any rail press: this button may be
        # replaced by the switch it asks for.
        self._owner.screen.call_later(self._owner.go_back)


class EvidenceReturns:
    """Own the single, visit-scoped way back from an opened evidence source."""

    def __init__(self, screen: LibraryScreen) -> None:
        self.screen = screen
        self.origin: EvidenceReturn | None = None

    @property
    def is_current(self) -> bool:
        """Whether there is an origin and no navigation since has retired it."""
        generation = self.screen._library_navigation_context_generation
        return self.origin is not None and self.origin.generation == generation

    @property
    def has_focus(self) -> bool:
        """Whether the way back holds focus, which a late load must not take."""
        return isinstance(self.screen.focused, _ReturnButton)

    def f6_stops(
        self, panes: tuple[WorkbenchPaneTarget, ...]
    ) -> tuple[WorkbenchPaneTarget, ...]:
        """Add the way back to the F6 cycle while it is offered.

        A note keeps Tab to itself, so F6 is the short key route out of one.
        """
        if not self.is_current:
            return panes
        button_id = "library-return-results"
        return (WorkbenchPaneTarget(button_id, (button_id,)), *panes)

    def button(self) -> Button:
        """Build the control for a compose of the Library screen."""
        return _ReturnButton(self)

    def set(self, origin: EvidenceReturn | None) -> None:
        """Offer (or, with ``None``, withdraw) the way back."""
        if origin is self.origin:
            return
        self.origin = origin
        if self.screen.is_mounted:
            for button in self.screen.query("#library-return-results"):
                button.display = origin is not None

    async def go_back(self) -> None:
        """Return through the normal rail guards; never re-run the search."""
        screen = self.screen
        if (origin := self.origin) is None:
            return
        authority = await screen._resolve_library_onboarding_admission_key()
        if origin is not self.origin:
            return
        if authority != origin.authority or not self.is_current:
            self.set(None)
            screen.notify("Library changed. Start a new search.", severity="warning")
            # Back into the open item, unless the user moved on during the wait.
            # While the terminal window is inactive, Textual holds focus here.
            held = screen.focused or screen.app._last_focused_on_app_blur
            if held is None or isinstance(held, _ReturnButton):
                screen.action_focus_previous_workbench_pane()
            return
        await screen._select_library_rail_row(LIBRARY_ROW_BROWSE_SEARCH)
        if screen._library_selected_row_id == LIBRARY_ROW_BROWSE_SEARCH:
            # Below 64 columns the switch focuses the query box, through the
            # app's queue. Join that queue behind it so the card has the last word.
            screen.call_after_refresh(screen.app.call_later, origin.restore, screen)

    async def open_source(
        self,
        source_type: str,
        record_id: str,
        *,
        display_name: str,
        evidence: tuple[int, str],
    ) -> None:
        """Open an evidence row's source and remember where it came from.

        Args:
            source_type: The row's ``_open_library_item_by_id`` source type.
            record_id: The item's id within that type.
            display_name: The evidence card's title, for a refusal to name.
            evidence: The card's index and its result id.
        """
        screen = self.screen
        if screen._library_selected_row_id != LIBRARY_ROW_BROWSE_SEARCH:
            return
        generation = screen._library_navigation_context_generation
        authority = await screen._resolve_library_onboarding_admission_key()
        panels = screen.query("#library-search-rag-panel")
        if not panels or generation != screen._library_navigation_context_generation:
            return
        scroll_y = panels.first().scroll_offset.y
        result = await screen._open_library_item_by_id(
            source_type, record_id, display_name=display_name
        )
        # Conversations open through the rail, which starts a new navigation
        # generation. The other types go straight to their detail and keep it.
        generation += int(source_type == "conversations")
        if (
            result is not LibraryEntryReconcileResult.SUPERSEDED
            and screen._library_navigation_context_generation == generation
            and screen._library_selected_row_id == _SOURCE_ROWS.get(source_type)
            and not screen._library_screen_suspended
            and (authority[2] != "server" or authority[4] is not None)
        ):
            index, result_id = evidence
            self.set(EvidenceReturn(authority, result_id, index, scroll_y, generation))
            # One rule for every source type: Enter goes back. The button leads the
            # Tab order, so Shift+Tab goes on into the item at its far end.
            screen.call_after_refresh(self._focus_button)

    def _focus_button(self) -> None:
        screen = self.screen
        if not self.is_current:
            return
        button = screen.query_one("#library-return-results", Button)
        # The user's own key put focus here, as a click or Tab would: a repaint
        # that lands later (a note's text arriving) must not move it on. Written
        # at once: `Widget.focus` defers, and an older focus event landing in
        # that gap would clear the mark.
        screen._library_input_focus = button
        screen.set_focus(button)

    @staticmethod
    def name_enter(
        shortcuts: tuple[tuple[str, str], ...], enter_label: str
    ) -> tuple[tuple[str, str], ...]:
        """Add the focused control's Enter to a set that names no Enter itself.

        The way back goes first: Media's own keys fill a 160-column footer, and
        whatever comes after them is not painted.
        """
        chip = (("enter", enter_label),)
        if enter_label == _RETURN_ENTER_LABEL:
            return chip + shortcuts
        return shortcuts + chip

    def footer(
        self,
        shortcuts: tuple[tuple[str, str], ...],
        enter_label: str,
    ) -> tuple[tuple[str, str], ...]:
        """Keep only the Search hints that do something from the focused control.

        ``o`` needs a focused evidence card. ``u`` also works from other controls
        once a stageable result exists, but types a letter inside a text field.
        """
        screen = self.screen
        on_card = screen._focused_library_rag_result_card_index() is not None
        can_stage = on_card or (
            bool(screen._rag_search_state.results)
            and not isinstance(screen.focused, Input)
            and screen._library_rag_panel_state().use_in_console_action.enabled
        )
        return tuple(
            ("enter", enter_label) if pair[0] == "enter" else pair
            for pair in shortcuts
            if (pair[0] != "enter" or enter_label)
            and (pair[0] != "o" or on_card)
            and (pair[0] != "u" or can_stage)
        )


def search_enter_label(screen: LibraryScreen, widget_id: str) -> str:
    """Name what Enter does on a Search control, or ``""`` for any other."""
    if widget_id in ("library-rag-query-input", "library-rag-run-query"):
        # TASK-34000.34 L-13 fix round 1: "ask <model>" in RAG Answer.
        return screen._library_rag_panel_state().query_state.enter_label
    if widget_id == "library-search-input":
        # TASK-34000.34 L-13 rail fix round 1 (review I1b): on the Search
        # canvas the rail's Enter runs in its mode ("ask <model>" in RAG
        # Answer); from any other canvas it runs Search.
        if screen._library_selected_row_id == LIBRARY_ROW_BROWSE_SEARCH:
            return screen._library_rag_panel_state().query_state.enter_label
        return library_rag_enter_label("search")
    if widget_id == "library-return-results":
        return _RETURN_ENTER_LABEL
    if widget_id == "library-rag-jump":
        return "focus evidence"
    if widget_id == "library-rag-mode-toggle":
        return "switch mode"
    if widget_id.startswith("library-rag-scope-toggle-"):
        source = widget_id.removeprefix("library-rag-scope-toggle-")
        return f"toggle {source.replace('-', ' ').capitalize()}"
    if widget_id.startswith("library-rag-result-card-"):
        return "select evidence"
    return ""
