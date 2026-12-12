"""Compact, literal slide and media selection for the saved Studio deck."""

from typing import NamedTuple

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Button, Input, Select, Static


class MediaChoice(NamedTuple):
    """A displayed link bound to its slide and verified local export name."""

    slide: int
    media_index: int
    name: str


class SlideMedia(Vertical):
    """Keep just one slide's links in the picker, even for a large presentation."""

    def __init__(self) -> None:
        super().__init__(classes="h-auto", disabled=True)
        self._slides: list[dict] = []
        self._number = Input(
            type="integer",
            max_length=7,
            id="research-studio-slide",
            compact=True,
            classes="settings-compact-input w-9",
        )
        self._picker = Select[MediaChoice](
            [],
            prompt="No linked media",
            id="research-studio-media",
            compact=True,
            classes="w-fill h-1",
        )
        self.path = Input(
            placeholder="Image or narration file path (absolute)",
            tooltip="PNG, JPEG, GIF or WebP (5 MiB) · MP3, WAV, AAC, FLAC, M4A, OGG or Opus (50 MiB)",
            id="research-studio-media-path",
            compact=True,
            classes="settings-compact-input",
        )

    def compose(self) -> ComposeResult:
        yield Static("Slide media saves immediately. Audio replaces narration.")
        with Horizontal(classes="research-studio-toolbar h-1"):
            yield Static("Slide", classes="w-6")
            yield self._number
            yield Static(
                "", markup=False, id="research-studio-slide-title", classes="w-fill"
            )
            yield Button("Previous", id="research-studio-slide-previous", compact=True)
            yield Button("Next", id="research-studio-slide-next", compact=True)
        with Horizontal(classes="research-studio-toolbar h-1"):
            yield self._picker
            yield Button(
                "Save media copy", id="research-studio-media-export", compact=True
            )
            yield Button("Unlink", id="research-studio-media-remove", compact=True)
        with Horizontal(classes="research-studio-toolbar h-1"):
            yield self.path
            yield Button("Link file", id="research-studio-media-link", compact=True)

    def show_slides(self, slides: list[dict]) -> None:
        """Refresh the committed media while retaining the current slide."""
        self._slides = slides
        self.disabled = False
        if not self._number.value:
            self._number.value = "1"
        else:
            self._show_slide()

    @property
    def slide(self) -> int | None:
        """Convert the user's one-based slide number into a verified index."""
        number = self._number.value
        if number.isdecimal() and 1 <= int(number) <= len(self._slides):
            return int(number) - 1
        return None

    @property
    def selected(self) -> MediaChoice | None:
        """Refuse a previous slide's selection while a number edit is pending."""
        item = self._picker.value
        return (
            item if isinstance(item, MediaChoice) and item.slide == self.slide else None
        )

    @on(Button.Pressed, "#research-studio-slide-previous")
    @on(Button.Pressed, "#research-studio-slide-next")
    def _navigate(self, event: Button.Pressed) -> None:
        slide = self.slide
        if slide is not None:
            delta = 1 if event.button.id == "research-studio-slide-next" else -1
            self._number.value = str(slide + 1 + delta)

    @on(Input.Changed, "#research-studio-slide")
    def _show_slide(self) -> None:
        slide = self.slide
        count = len(self._slides)
        self.query_one("#research-studio-slide-previous").disabled = (
            slide is None or slide == 0
        )
        self.query_one("#research-studio-slide-next").disabled = (
            slide is None or slide == count - 1
        )
        self.query_one("#research-studio-media-link").disabled = slide is None
        label = f"Enter 1–{count}"
        items = []
        if slide is not None:
            title = self._slides[slide]["title"]
            label = f"of {count} · {' '.join(title[:100].split()) or 'Untitled'}"
            items = [
                MediaChoice(slide, entry["index"], entry["name"])
                for entry in self._slides[slide]["media"]
            ]
        self.query_one("#research-studio-slide-title", Static).update(label)
        self._picker.disabled = not items
        self._picker.prompt = "Choose linked media" if items else "No linked media"
        self._picker.set_options(
            (Text(f"{position}/{len(items)} · {item.name}"), item)
            for position, item in enumerate(items, 1)
        )
        if items:
            self._picker.value = items[0]
        self._show_actions()

    @on(Select.Changed, "#research-studio-media")
    def _show_actions(self) -> None:
        blank = self.selected is None
        self.query_one("#research-studio-media-export").disabled = blank
        self.query_one("#research-studio-media-remove").disabled = blank
