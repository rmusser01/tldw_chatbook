"""Read-only versions of a saved Studio presentation."""

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widgets import Select, Static, TextArea


def _label(version: dict, current: int) -> Text:
    """Keep user text literal and the version number visible on narrow terminals."""
    number = version["number"]
    count = version["slide_count"]
    title = " ".join(version["title"][:100].split())
    first = " ".join(version["first_slide"][:100].split())
    return Text(
        f"Version {number}{' (current)' if number == current else ''} · "
        f"{count} {'slide' if count == 1 else 'slides'} · {title} · {first}",
        no_wrap=True,
        overflow="ellipsis",
    )


class PresentationHistory(Vertical):
    """Bind restore to a completed preview, never a pending picker change."""

    def __init__(self) -> None:
        super().__init__()
        self.display = False
        self.picker = Select[int](
            [("Loading versions…", 0)],
            allow_blank=False,
            compact=True,
            id="research-studio-version",
            classes="w-full h-1",
        )
        self._preview = TextArea(
            read_only=True,
            tab_behavior="focus",
            id="research-studio-version-preview",
            classes="status-area h-fill m-0 p-inline-1",
        )
        self._current = 0
        self._previewed: int | None = None

    def compose(self) -> ComposeResult:
        yield self.picker
        yield self._preview
        yield Static("Restore keeps all versions and saves changes as a new version.")

    def begin(self, versions: list[dict], title: str, slides: list[dict]) -> None:
        """Start at the saved project already loaded in the editor."""
        self._current = versions[-1]["number"]
        with self.picker.prevent(Select.Changed):
            self.picker.set_options(
                (_label(version, self._current), version["number"])
                for version in reversed(versions)
            )
        self.show_version(self._current, title, slides)

    def clear_preview(self) -> None:
        """A failed or pending read must not leave the previous slide text visible."""
        self._previewed = None
        self._preview.load_text("")

    def show_version(self, number: int, title: str, slides: list[dict]) -> None:
        """Preview the ordered slide text, speaker notes and local media names."""
        lines = [title]
        for index, slide in enumerate(slides, 1):
            lines.extend(("", f"{index}. {slide['title']}", slide["content"]))
            if notes := slide["speaker_notes"]:
                lines.append(f"Speaker notes · {notes}")
            if media := slide["media"]:
                lines.append("Media · " + ", ".join(item["name"] for item in media))
        self._preview.load_text("\n".join(lines))
        self._previewed = number

    @property
    def restore_target(self) -> int | None:
        """Allow only a historical version matching the visible selection."""
        if self.picker.value == self._previewed and self._previewed != self._current:
            return self._previewed
        return None
