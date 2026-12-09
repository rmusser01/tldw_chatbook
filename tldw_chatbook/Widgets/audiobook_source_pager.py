"""Bounded source-page navigation shared by the two audiobook pickers."""

from collections.abc import Awaitable, Callable
from typing import Any

from textual import on, work
from textual.app import ComposeResult
from textual.containers import Horizontal
from textual.widgets import Button, Static
from textual.worker import get_current_worker

SOURCE_PAGE_SIZE = 50
SourceRows = list[dict[str, Any]]
SourceLoader = Callable[[str, int], Awaitable[tuple[SourceRows, bool]]]


class AudioSourcePager(Horizontal):
    """Load one page for the current search and cancel superseded requests."""

    def __init__(
        self,
        loader: SourceLoader,
        display_page: Callable[[SourceRows], Awaitable[None]],
        has_more: bool,
    ):
        super().__init__(classes="search-row")
        self.loader = loader
        self.display_page = display_page
        self.has_more = has_more
        self.search_text = ""
        self.page_offset = 0

    def compose(self) -> ComposeResult:
        yield Button("Previous", id="source-previous", disabled=True)
        yield Static("Page 1", id="source-page")
        yield Button("Next", id="source-next", disabled=not self.has_more)

    def search(self, text: str) -> None:
        self._load(text.strip(), 0)

    @on(Button.Pressed)
    def change_page(self, event: Button.Pressed) -> None:
        event.stop()
        step = (
            SOURCE_PAGE_SIZE if event.button.id == "source-next" else -SOURCE_PAGE_SIZE
        )
        self._load(self.search_text, max(0, self.page_offset + step))

    @work(exclusive=True, group="audiobook-source-page")
    async def _load(self, query: str, offset: int) -> None:
        worker = get_current_worker()
        previous = self.query_one("#source-previous", Button)
        following = self.query_one("#source-next", Button)
        previous.disabled = following.disabled = True
        try:
            rows, has_more = await self.loader(query, offset)
            if worker.is_cancelled or not self.is_mounted:
                return
            if offset and not rows:
                # The local Notes listing does not return an exact total.
                self.has_more = False
            else:
                await self.display_page(rows)
                if worker.is_cancelled or not self.is_mounted:
                    return
                self.search_text, self.page_offset, self.has_more = (
                    query,
                    offset,
                    has_more,
                )
                label = (
                    f"Page {offset // SOURCE_PAGE_SIZE + 1}" if rows else "No matches"
                )
                self.query_one("#source-page", Static).update(label)
        except Exception as error:
            if not worker.is_cancelled and self.is_mounted:
                self.notify(
                    f"Could not load sources: {error}", severity="error", markup=False
                )
        finally:
            if not worker.is_cancelled and self.is_mounted:
                previous.disabled = self.page_offset == 0
                following.disabled = not self.has_more
