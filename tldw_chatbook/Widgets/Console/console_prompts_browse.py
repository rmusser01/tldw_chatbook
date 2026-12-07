"""Source-scoped Browse renderer for :class:`ConsolePromptsModal`."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.events import Key
from textual.message import Message
from textual.widgets import Button, Input, Select, Static

from ...Prompt_Management import (
    PROMPT_DRAFT_SHELF_CAPACITY,
)
from ..glyph_fallback import resolve_glyph
from .console_prompts_state import PromptBrowseResult, PromptSource


def _row_token(identifier: str) -> str:
    if identifier and all(char.isalnum() or char in "_-" for char in identifier):
        return identifier
    return f"encoded-{identifier.encode('utf-8').hex()}"


def _identifier(item: Mapping[str, Any]) -> str:
    value = (
        item.get("source_id")
        or item.get("id")
        or item.get("uuid")
        or item.get("name", "")
    )
    return str(value)


class ConsolePromptsBrowse(Vertical):
    """Render Prompt rows and emit source/search/pagination intent only."""

    class MixinsRequested(Message):
        """Open chat mix-in controls in this Workbench."""

    class ImproveRequested(Message):
        """Open model-assisted prompt choices."""

    class ConfigureProviderRequested(Message):
        """Open the host Console's provider/model recovery surface."""

    class SourceChanged(Message):
        def __init__(self, source: PromptSource) -> None:
            self.source = source
            super().__init__()

    class QueryChanged(Message):
        def __init__(self, query: str) -> None:
            self.query = query
            super().__init__()

    class PageRequested(Message):
        def __init__(self, page: int) -> None:
            self.page = page
            super().__init__()

    class RetryRequested(Message):
        """Retry the active list/search operation."""

    class ArtifactSelected(Message):
        def __init__(self, identifier: str) -> None:
            self.identifier = identifier
            super().__init__()

    def __init__(
        self,
        *,
        source: PromptSource,
        query: str,
        page: int,
        improve_unavailable_reason: str = "",
        can_configure_provider: bool = False,
        manual_improve_available: bool = False,
        mixin_count: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._mixin_count = mixin_count
        self._source = source
        self._query = query
        self._page = page
        self._improve_unavailable_reason = improve_unavailable_reason.strip()
        self._can_configure_provider = bool(can_configure_provider)
        self._manual_improve_available = bool(manual_improve_available)
        self._row_ids: dict[str, str] = {}
        self._row_tokens: list[str] = []
        self._highlighted_index = -1

    def compose(self) -> ComposeResult:
        sep = resolve_glyph("·")
        dash = resolve_glyph("—")
        ellipsis = resolve_glyph("…")
        yield Button(
            Text(
                f"Mix-ins {sep} {self._mixin_count} enabled"
                if self._mixin_count is not None
                else "Mix-ins"
            ),
            id="console-prompts-mixins",
            compact=True,
        )
        improve = Button(
            "Improve My Prompt",
            id="console-prompts-improve",
            classes="console-prompts-primary-action",
            disabled=bool(
                self._improve_unavailable_reason and not self._manual_improve_available
            ),
        )
        if self._improve_unavailable_reason:
            improve.tooltip = self._improve_unavailable_reason
        yield improve
        yield Static(
            (
                (
                    f"Model improvement unavailable {dash} {self._improve_unavailable_reason} "
                    "Browse and structured Recipe editing remain available."
                    if self._manual_improve_available
                    else f"Improve unavailable {dash} {self._improve_unavailable_reason} "
                    "Browse and manual editing remain available."
                )
                if self._improve_unavailable_reason
                else "Browse saved Prompts and Recipes by one source at a time."
            ),
            id="console-prompts-model-status",
            markup=False,
        )
        if self._improve_unavailable_reason and self._can_configure_provider:
            yield Button(
                "Configure provider / model",
                id="console-prompts-configure-provider",
                compact=True,
            )
        with Horizontal(id="console-prompts-browse-controls"):
            yield Select(
                (
                    ("Draft Shelf", "draft_shelf"),
                    ("Local", "local"),
                    ("Server", "server"),
                ),
                value=self._source,
                allow_blank=False,
                id="console-prompts-source",
            )
            yield Input(
                value=self._query,
                placeholder="Search names, tags, details, and Prompt content",
                id="console-prompts-search",
            )
        yield Static(
            f"Loading Prompt Library{ellipsis}",
            id="console-prompts-browse-status",
            markup=False,
        )
        retry = Button("Retry", id="console-prompts-retry", compact=True)
        retry.display = False
        yield retry
        with VerticalScroll(id="console-prompts-results"):
            yield Vertical(id="console-prompts-result-list")
        with Horizontal(id="console-prompts-pagination"):
            yield Button("Previous", id="console-prompts-previous", disabled=True)
            yield Static("Page 1 of 1", id="console-prompts-page", markup=False)
            yield Button("Next", id="console-prompts-next", disabled=True)

    def apply_compact_layout(self, *, short: bool, keep_horizontal: bool = True) -> None:
        """Compact vertical chrome on short viewports (e.g. 80x24) so pagination never clips."""
        if not self.is_mounted:
            return
        improve = self.query_one("#console-prompts-improve", Button)
        improve.styles.height = 1 if short else None
        improve.styles.min_height = 1 if short else None
        controls = self.query_one("#console-prompts-browse-controls", Horizontal)
        source = self.query_one("#console-prompts-source", Select)
        search = self.query_one("#console-prompts-search", Input)
        if short and keep_horizontal:
            controls.styles.layout = "horizontal"
            controls.styles.height = 1
            controls.styles.min_height = 1
            controls.styles.margin = (0, 0, 0, 0)
            source.compact = True
            search.compact = True
            source.styles.width = 20
            source.styles.height = 1
            search.styles.width = "1fr"
            search.styles.height = 1
        else:
            controls.styles.layout = None
            controls.styles.height = None
            controls.styles.min_height = None
            controls.styles.margin = None
            source.compact = False
            search.compact = False
            source.styles.width = None
            source.styles.height = None
            search.styles.width = None
            search.styles.height = None
        results = self.query_one("#console-prompts-results", VerticalScroll)
        results.styles.min_height = 2 if short else None
        results.styles.margin = (0, 0, 0, 0) if short else None
        pagination = self.query_one("#console-prompts-pagination", Horizontal)
        pagination.styles.height = 1 if short else None
        pagination.styles.min_height = 1 if short else None
        page_label = self.query_one("#console-prompts-page", Static)
        page_label.styles.height = 1 if short else None
        for button in pagination.query(Button):
            button.styles.height = 1 if short else None
            button.styles.min_height = 1 if short else None

    def show_loading(self, *, source: PromptSource, query: str) -> None:
        action = "Searching" if query.strip() else "Loading"
        source_label = (
            "Draft Shelf"
            if source == "draft_shelf"
            else f"{source.title()} Prompt Library"
        )
        self.show_status(
            f"{action} {source_label}{resolve_glyph('…')}",
            retry=False,
        )

    def show_status(self, message: str, *, retry: bool = False) -> None:
        self.query_one("#console-prompts-browse-status", Static).update(message)
        self.query_one("#console-prompts-retry", Button).display = retry

    async def show_result(self, result: PromptBrowseResult, *, query: str) -> None:
        self._source = result.source
        self._query = query
        self._page = result.page
        rows = self.query_one("#console-prompts-result-list", Vertical)
        await rows.remove_children()
        self._row_ids.clear()
        self._row_tokens.clear()
        self._highlighted_index = -1
        sep = resolve_glyph("·")
        dash = resolve_glyph("—")
        arrows = f"{resolve_glyph('↑')}/{resolve_glyph('↓')}"
        for item in result.items:
            identifier = _identifier(item)
            token = _row_token(str(item.get("id") or identifier))
            self._row_ids[token] = identifier
            self._row_tokens.append(token)
            updated = item.get("updated_at") or item.get("last_modified")
            label = Text()
            if result.source == "draft_shelf":
                label.append(
                    str(item.get("display_name") or "Untitled draft"), style="bold"
                )
                preview = str(item.get("preview") or "").strip()
                metadata = (
                    f"Draft Shelf {sep} Updated {updated}" if updated else "Draft Shelf"
                )
                label.append(f"\n{preview}\n{metadata}" if preview else f"\n{metadata}")
            else:
                artifact_type = str(item.get("artifact_type") or "prompt").title()
                source = str(item.get("backend") or result.source).title()
                has_system = bool(item.get("has_system_prompt"))
                has_user = bool(item.get("has_user_prompt"))
                prompt_mode = (
                    "System + User"
                    if has_system and has_user
                    else "System"
                    if has_system
                    else "User"
                    if has_user
                    else "No prompt content"
                )
                metadata = (
                    f"{artifact_type} {sep} {source}"
                    if artifact_type == "Mixin"
                    else f"{artifact_type} {sep} {source} {sep} {prompt_mode}"
                )
                if updated:
                    metadata += f" {sep} Updated {updated}"
                label.append(str(item.get("name") or "Untitled Prompt"), style="bold")
                label.append(f"\n{metadata}")
            await rows.mount(
                Button(
                    label,
                    id=f"console-prompts-result-{token}",
                    classes="console-prompts-result",
                )
            )

        if result.items:
            if query.strip():
                shown = len(result.items)
                if shown < result.total_items:
                    self.show_status(
                        f"Showing {shown} of {result.total_items} matches. "
                        "Refine the search to narrow the results."
                    )
                else:
                    self.show_status(
                        f"{result.total_items} "
                        f"match{'es' if result.total_items != 1 else ''}. "
                        f"Use {arrows} then Enter, or select a row."
                    )
            elif result.source == "draft_shelf":
                if result.total_items >= PROMPT_DRAFT_SHELF_CAPACITY:
                    self.show_status(
                        f"Draft Shelf is full {dash} "
                        f"{PROMPT_DRAFT_SHELF_CAPACITY} of "
                        f"{PROMPT_DRAFT_SHELF_CAPACITY} saved drafts. "
                        "Delete an entry before saving another."
                    )
                else:
                    self.show_status(
                        f"Draft Shelf {sep} {result.total_items} of "
                        f"{PROMPT_DRAFT_SHELF_CAPACITY} saved "
                        f"draft{'s' if result.total_items != 1 else ''}. "
                        f"Use {arrows} then Enter, or select a row."
                    )
            else:
                self.show_status(
                    f"{result.total_items} item{'s' if result.total_items != 1 else ''} "
                    f"in {result.source.title()} {sep} Prompt, Recipe and Mix-in types are labeled below."
                )
        elif query.strip():
            self.show_status(
                f'No matches for "{query.strip()}" {dash} Change the query or switch source.'
            )
        else:
            if result.source == "draft_shelf":
                self.show_status(
                    f"Draft Shelf is empty {dash} save an unsent Console message from the composer menu."
                )
            else:
                self.show_status(
                    f"{result.source.title()} Prompt Library is empty {dash} "
                    "Create or save a Prompt, then Retry."
                )
        self.query_one("#console-prompts-page", Static).update(
            f"Page {result.page} of {result.total_pages}"
        )
        self.query_one("#console-prompts-previous", Button).disabled = result.page <= 1
        self.query_one("#console-prompts-next", Button).disabled = (
            bool(query.strip()) or result.page >= result.total_pages
        )

    @on(Button.Pressed)
    def _button_pressed(self, event: Button.Pressed) -> None:
        button_id = event.button.id or ""
        if not button_id.startswith("console-prompts-"):
            return
        if button_id == "console-prompts-mixins":
            event.stop()
            self.post_message(self.MixinsRequested())
        elif button_id == "console-prompts-improve":
            event.stop()
            self.post_message(self.ImproveRequested())
        elif button_id == "console-prompts-configure-provider":
            event.stop()
            self.post_message(self.ConfigureProviderRequested())
        elif button_id == "console-prompts-retry":
            event.stop()
            self.post_message(self.RetryRequested())
        elif button_id == "console-prompts-previous":
            event.stop()
            self.post_message(self.PageRequested(max(1, self._page - 1)))
        elif button_id == "console-prompts-next":
            event.stop()
            self.post_message(self.PageRequested(self._page + 1))
        elif button_id.startswith("console-prompts-result-"):
            event.stop()
            token = button_id.removeprefix("console-prompts-result-")
            identifier = self._row_ids.get(token)
            if identifier is not None:
                self.post_message(self.ArtifactSelected(identifier))

    @on(Select.Changed, "#console-prompts-source")
    def _source_changed(self, event: Select.Changed) -> None:
        value = str(event.value)
        if value in {"local", "server", "draft_shelf"} and value != self._source:
            event.stop()
            self.post_message(self.SourceChanged(value))  # type: ignore[arg-type]

    @on(Input.Changed, "#console-prompts-search")
    def _query_changed(self, event: Input.Changed) -> None:
        if event.value == self._query:
            return
        event.stop()
        self.post_message(self.QueryChanged(event.value))

    def focus_search(self) -> None:
        """Keep typing and row navigation anchored in the search field.

        Returns:
            None.
        """

        self.query_one("#console-prompts-search", Input).focus()

    def on_key(self, event: Key) -> None:
        """Navigate result rows without moving focus away from search.

        Args:
            event: Textual key event received while the browse widget is active.

        Returns:
            None.
        """

        if not isinstance(self.app.focused, Input) or not self._row_tokens:
            return
        if event.key in {"down", "up"}:
            event.stop()
            direction = 1 if event.key == "down" else -1
            if self._highlighted_index < 0:
                self._highlighted_index = (
                    0 if direction > 0 else len(self._row_tokens) - 1
                )
            else:
                self._highlighted_index = (self._highlighted_index + direction) % len(
                    self._row_tokens
                )
            self._sync_highlight()
            return
        if event.key == "enter" and self._highlighted_index >= 0:
            event.stop()
            token = self._row_tokens[self._highlighted_index]
            identifier = self._row_ids.get(token)
            if identifier is not None:
                self.post_message(self.ArtifactSelected(identifier))

    def _sync_highlight(self) -> None:
        for index, token in enumerate(self._row_tokens):
            row = self.query_one(f"#console-prompts-result-{token}", Button)
            selected = index == self._highlighted_index
            row.set_class(selected, "highlighted")
            if selected:
                row.scroll_visible(animate=False, immediate=True)


__all__ = ["ConsolePromptsBrowse"]
