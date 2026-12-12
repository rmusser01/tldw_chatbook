"""Slide navigation, editing and media controls for the saved Studio project."""

from typing import NamedTuple

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, Input, Select, Static, TextArea


class SlideFields(VerticalScroll):
    """A separate text draft for the selected slide and embedded project title."""

    def __init__(self) -> None:
        super().__init__()
        self.display = False
        self.index = 0
        self._original: dict[str, str] = {}
        self._project = Input(
            id="research-studio-project-title", classes="settings-compact-input"
        )
        self._title = Input(
            id="research-studio-slide-heading", classes="settings-compact-input"
        )
        self._body = TextArea(
            id="research-studio-slide-body",
            classes="form-textarea h-5 m-0",
            tab_behavior="focus",
        )
        self._notes = TextArea(
            id="research-studio-slide-notes",
            classes="form-textarea h-5 m-0",
            tab_behavior="focus",
        )

    def compose(self) -> ComposeResult:
        for caption, field in (
            ("Project title", self._project),
            ("Slide title", self._title),
        ):
            with Horizontal(classes="h-1"):
                yield Static(caption, classes="form-label m-0 w-16")
                yield field
        self._body.border_title = "Slide text"
        self._notes.border_title = "Speaker notes"
        yield self._body
        yield self._notes

    def begin(self, project: "SlideMedia", index: int) -> None:
        """Start with the saved revision, never the workspace card's pending label."""
        self.index = index
        slide = project.slides[index]
        self._project.value = project.project_title
        self._title.value = slide["title"]
        self._body.load_text(slide["content"])
        self._notes.load_text(slide["speaker_notes"])
        self._original = self.values()
        self.display = True
        self.scroll_home(animate=False)
        self._title.focus()

    def values(self) -> dict[str, str]:
        """Capture immutable text values on the UI thread before a save."""
        return dict(
            project_title=self._project.value,
            title=self._title.value,
            content=self._body.text,
            speaker_notes=self._notes.text,
        )

    @property
    def dirty(self) -> bool:
        return self.display and self.values() != self._original


class MediaChoice(NamedTuple):
    """A displayed link bound to its slide and verified local export name."""

    slide: int
    media_index: int
    name: str


class SlideMedia(Vertical):
    """Keep just one slide's links in the picker, even for a large presentation."""

    def __init__(self) -> None:
        super().__init__(classes="h-auto", disabled=True)
        self.slides: list[dict] = []
        self.project_title = ""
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
        yield Static("Slide actions save immediately. Audio replaces narration.")
        with Horizontal(classes="research-studio-toolbar h-1"):
            yield Static("Slide", classes="w-6")
            yield self._number
            yield Static(
                "", markup=False, id="research-studio-slide-title", classes="w-fill"
            )
            yield Button("Previous", id="research-studio-slide-previous", compact=True)
            yield Button("Next", id="research-studio-slide-next", compact=True)
        with Horizontal(classes="research-studio-toolbar h-1"):
            yield Button("Edit slide", id="research-studio-slide-edit", compact=True)
            yield Button(
                "Add slide",
                id="research-studio-slide-add",
                compact=True,
                tooltip="Insert a blank slide after this one",
            )
            yield Button("Move up", id="research-studio-slide-up", compact=True)
            yield Button("Move down", id="research-studio-slide-down", compact=True)
            yield Button(
                "Remove slide", id="research-studio-slide-remove", compact=True
            )
        with Horizontal(classes="research-studio-toolbar h-1"):
            yield self._picker
            yield Button(
                "Save media copy", id="research-studio-media-export", compact=True
            )
            yield Button("Unlink", id="research-studio-media-remove", compact=True)
        with Horizontal(classes="research-studio-toolbar h-1"):
            yield self.path
            yield Button("Link file", id="research-studio-media-link", compact=True)

    def show_project(self, project: dict, index: int) -> None:
        """Follow the edited slide, or its neighbour after deletion."""
        self.project_title = project["title"]
        self.slides = project["slides"]
        self.disabled = False
        with self._number.prevent(Input.Changed):
            self._number.value = str(min(index + 1, len(self.slides)))
        self._show_slide()

    @property
    def slide(self) -> int | None:
        """Convert the user's one-based slide number into a verified index."""
        number = self._number.value
        if number.isdecimal() and 1 <= int(number) <= len(self.slides):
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
        count = len(self.slides)
        for action in ("previous", "up"):
            self.query_one(f"#research-studio-slide-{action}").disabled = (
                slide is None or slide == 0
            )
        for action in ("next", "down"):
            self.query_one(f"#research-studio-slide-{action}").disabled = (
                slide is None or slide == count - 1
            )
        self.query_one("#research-studio-slide-edit").disabled = slide is None
        self.query_one("#research-studio-slide-add").disabled = slide is None
        self.query_one("#research-studio-slide-remove").disabled = (
            slide is None or count == 1
        )
        self.query_one("#research-studio-media-link").disabled = slide is None
        label = f"Enter 1–{count}"
        items = []
        if slide is not None:
            title = self.slides[slide]["title"]
            label = f"of {count} · {' '.join(title[:100].split()) or 'Untitled'}"
            items = [
                MediaChoice(slide, entry["index"], entry["name"])
                for entry in self.slides[slide]["media"]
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
