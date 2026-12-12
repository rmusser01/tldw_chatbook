"""One visit-scoped jump back to a Library search, without replaying it."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from textual.widgets import Button

from ...Library.library_shell_state import LIBRARY_ROW_BROWSE_SEARCH
from ...Widgets.Library.library_canvas_sync import library_row_button

if TYPE_CHECKING:
    from ..Screens.library_screen import LibraryScreen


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


def return_button(visible: bool) -> Button:
    """Keep a single control available across in-place canvas replacements."""
    # The same button survives a fast round trip. A previous press's
    # active animation would silently swallow the next click.
    button = library_row_button(
        "Return to results", id="library-return-results", compact=True
    )
    button.display = visible
    return button
