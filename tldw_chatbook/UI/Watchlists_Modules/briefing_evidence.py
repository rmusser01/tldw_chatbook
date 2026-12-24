"""Responsive citation rows and exact metadata for a written briefing."""

from datetime import timezone
from typing import Any

from rich.text import Text
from textual import events
from textual.widgets import DataTable

from ...Subscriptions.html_text import strip_control_characters
from .humane_time import parse_timestamp


def briefing_details(row: dict[str, Any], citations: list[dict[str, Any]]) -> Text:
    """Disclose the actual timestamp floor and item watermark separately.

    The DB's upper bound is an item ID. The creation time labels the attempt,
    not a timestamp filter on eligible items.
    """
    lines = [f"Briefing #{row['id']}"]
    for label, field in (
        ("Coverage starts", "covers_from_ts"),
        ("Attempt", "created_at"),
    ):
        stamp = parse_timestamp(row.get(field))
        if stamp:
            lines.append(f"{label} (UTC) {stamp.astimezone(timezone.utc).isoformat()}")
    if row.get("covers_through_item_id") is not None:
        lines.append(f"Through item {row['covers_through_item_id']}")
    if citations:
        lines.append("Cited items " + ", ".join(str(c["item_id"]) for c in citations))
    return Text("\n".join(lines))


class CitationTable(DataTable):
    """Wrap long titles within the space left by the availability column."""

    def __init__(self, briefing_id: int, citations: list[dict[str, Any]]) -> None:
        super().__init__(id="artifacts-citations-table", cursor_type="row")
        self._citations = citations
        self._briefing_id = briefing_id
        self._width = 0
        self._focus_item: int | None = None

    def on_key(self, event: events.Key) -> None:
        """Jump to timing without opening the editor or making a change."""
        if event.key == "t" and (
            schedule := self.screen.query_one_optional("#artifacts-edit-schedule")
        ):
            event.stop()
            event.prevent_default()
            self.screen.set_focus(schedule)

    @property
    def citation_key(self) -> tuple[int, int]:
        """Return the briefing and item identities at the current cursor."""
        return self._briefing_id, self._citations[self.cursor_row]["item_id"]

    def restore_citation(self, item_id: int) -> None:
        """Defer focus until the first resize has supplied column widths."""
        if not self.row_count:
            self._focus_item = item_id
            return
        for index, citation in enumerate(self._citations):
            if citation["item_id"] == item_id:
                self.move_cursor(row=index, animate=False)
                self.focus()
                return

    def on_resize(self, event: events.Resize) -> None:
        """Refit the two columns without replacing the focused table."""
        width = event.size.width
        if self._width == width:
            return
        self._width = width
        index = self.cursor_row
        self.clear(columns=True)
        available = "Not available"
        padding = 4 * self.cell_padding + self.styles.scrollbar_size_vertical
        heading = (
            "Citation · t Schedule"
            if self.screen.query("#artifacts-edit-schedule")
            else "Citation"
        )
        self.add_column(heading, width=max(1, width - len(available) - padding))
        self.add_column("Status", width=len(available))
        for citation in self._citations:
            self.add_row(
                Text(strip_control_characters(str(citation.get("label") or ""))),
                Text("Available" if citation.get("available") else available),
                height=None,
                key=str(citation["item_id"]),
            )
        self.move_cursor(row=index, animate=False)
        if self._focus_item is not None:
            self.restore_citation(self._focus_item)
            self._focus_item = None
