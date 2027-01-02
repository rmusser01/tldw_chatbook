"""A page of references resolved against the primary Studio owners."""

from collections.abc import Mapping
from dataclasses import dataclass

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widgets import Button, Select, Static

from ...Research_Workspace.studio_models import StudioOwnerKind, WorkspaceOutputRef
from .studio_output_card import output_label


_READS_WHOLE_SOURCES = {
    StudioOwnerKind.SERVER_DATA_TABLE,
    StudioOwnerKind.SERVER_SLIDES,
}


def history_key(output: WorkspaceOutputRef) -> str:
    return f"{output.owner_kind}:{output.owner_id}"


@dataclass(frozen=True, slots=True)
class StudioHistoryRow:
    output: WorkspaceOutputRef
    record: Mapping | None
    sources_changed: bool

    @property
    def title(self) -> str:
        record = self.record or {}
        return str(
            record.get("title")
            or record.get("name")
            or output_label(self.output.output_kind)
        )

    @property
    def owner_state(self) -> str:
        """Say why the record is not the saved item; empty when it is."""
        return str(self.record.get("owner_state") or "") if self.record else "missing"

    @property
    def evidence(self) -> str:
        """Say how much was read when Studio itself chose the excerpts."""
        count = len(self.output.source_snapshot)
        record = self.record or {}
        generation = (record.get("producer_metadata") or {}).get(
            "research_generation"
        ) or {}
        imported = (record.get("metadata") or {}).get(
            "research_run_ref"
        ) or generation.get("research_run_ref")
        if not count or imported or self.output.owner_kind in _READS_WHOLE_SOURCES:
            return ""
        return f"Based on excerpts from {count} source{'' if count == 1 else 's'}"

    @property
    def truncated(self) -> bool:
        """Whether the Server item records that its answer was cut off."""
        producer = (self.record or {}).get("producer_metadata")
        return isinstance(producer, Mapping) and bool(
            producer.get("research_truncated")
        )

    @property
    def content(self) -> str:
        record = self.record or {}
        metadata = record.get("metadata")
        content = (
            metadata.get("content")
            if isinstance(metadata, Mapping)
            else record.get("content")
        )
        return content if isinstance(content, str) else ""


class ResearchStudioHistory(Vertical):
    def __init__(self) -> None:
        super().__init__(classes="research-studio-history")
        self.rows: dict[str, StudioHistoryRow] = {}
        self.incomplete = False

    def compose(self) -> ComposeResult:
        yield Static("Output history", classes="research-pane-title")
        yield Select([], prompt="Saved outputs", id="research-studio-history")
        yield Static("", id="research-studio-history-detail", markup=False)
        yield Button(
            "Output actions",
            id="research-studio-output-actions",
            compact=True,
            disabled=True,
        )
        yield Button(
            "Previous outputs",
            id="research-studio-previous",
            compact=True,
            disabled=True,
        )
        yield Button(
            "More saved outputs", id="research-studio-next", compact=True, disabled=True
        )

    @property
    def current(self) -> StudioHistoryRow | None:
        value = self.query_one(Select).value
        return self.rows.get(value) if isinstance(value, str) else None

    def sync_page(
        self, rows, *, preferred="", offset=0, has_more=False, incomplete=False
    ) -> None:
        self.incomplete = incomplete
        select = self.query_one(Select)
        previous = preferred or select.value
        self.rows = {history_key(row.output): row for row in rows}
        select.set_options(
            (Text(row.title), owner_id) for owner_id, row in self.rows.items()
        )
        select.value = (
            previous if previous in self.rows else next(iter(self.rows), Select.NULL)
        )
        self.query_one("#research-studio-previous", Button).disabled = not offset
        self.query_one("#research-studio-next", Button).disabled = not has_more
        self.sync_selection()

    def sync_selection(self) -> None:
        row = self.current
        detail = "No saved outputs."
        if row:
            detail = {
                "": f"Version {row.output.owner_version}",
                "missing": "Missing canonical item",
                "changed": "Changed in its owner since generation",
                "unreadable": "The owner could not be read",
            }[row.owner_state]
            if row.truncated:
                detail += " · Cut off at the Max output tokens limit"
            if row.sources_changed:
                detail += " · Sources changed since generation"
        if self.incomplete:
            detail += " · Some outputs could not be loaded"
        self.query_one("#research-studio-history-detail", Static).update(detail)
        self.query_one("#research-studio-output-actions", Button).disabled = row is None
