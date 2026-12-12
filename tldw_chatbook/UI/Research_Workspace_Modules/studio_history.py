"""Read-only versions of a saved Studio output or presentation project."""

from collections.abc import Iterable

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widgets import Select, Static, TextArea

from ...Workspaces.research_studio import StudioArtifact


def _label(number: int, current: int, description: str) -> Text:
    """Keep user text literal and the version number visible on narrow terminals."""
    return Text(
        f"Version {number}{' (current)' if number == current else ''} · "
        + " ".join(description.split()),
        no_wrap=True,
        overflow="ellipsis",
    )


def _deck_description(version: dict) -> str:
    count = version["slide_count"]
    return (
        f"{count} {'slide' if count == 1 else 'slides'} · "
        f"{version['title'][:100]} · {version['first_slide'][:100]}"
    )


def _output_preview(output: StudioArtifact) -> str:
    """Show saved text, study items and original file details without rendering markup."""
    lines = [output.title]
    if file := output.file:
        lines.append(
            f"{file['display_name']} · {file['size_bytes']:,} bytes · {file['mime_type']}"
        )
        lines.append(f"SHA-256 · {file['sha256']}")
    if output.source_ids:
        details = output.metadata.get("sourceDetails")
        sources = (
            [
                details[i].get("title") or details[i].get("label") or source_id
                for i, source_id in enumerate(output.source_ids)
            ]
            if details
            else output.source_ids
        )
        lines.append(f"Linked sources ({len(sources)}) · " + ", ".join(sources))
    for text in dict.fromkeys((output.content, output.summary, output.preview_text)):
        if text:
            lines.extend(("", text))
    if diagram := output.data.get("mermaid"):
        if diagram != output.content:
            lines.extend(("", diagram))
    if table := output.data.get("table"):
        lines.extend(("", " | ".join(table["headers"])))
        lines.extend(" | ".join(row) for row in table["rows"])
    for index, card in enumerate(output.data.get("flashcards", ()), 1):
        lines.extend(("", f"{index}. {card['front']}", card["back"]))
    for index, question in enumerate(output.data.get("questions", ()), 1):
        lines.extend(("", f"{index}. {question['question']}"))
        lines.extend(f"• {option}" for option in question.get("options", ()))
        lines.append(f"Answer · {question['answer']}")
        if explanation := question.get("explanation"):
            lines.append(explanation)
    return "\n".join(lines)


class StudioHistory(Vertical):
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

    def _begin(self, current: int, descriptions: Iterable[tuple[int, str]]) -> None:
        self._current = current
        with self.picker.prevent(Select.Changed):
            self.picker.set_options(
                (_label(number, current, description), number)
                for number, description in descriptions
            )

    def begin(self, versions: list[dict], title: str, slides: list[dict]) -> None:
        """Start at the saved project already loaded in the editor."""
        self._begin(
            versions[-1]["number"],
            ((row["number"], _deck_description(row)) for row in reversed(versions)),
        )
        self.show_version(self._current, title, slides)

    def show_output(self, versions: list[StudioArtifact], number: int | None) -> None:
        """Number snapshots by their position, independently of the card revision."""
        if not versions:
            raise ValueError("No saved Studio versions")
        if number is None:
            number = len(versions)
            self._begin(
                number,
                (
                    (index, versions[index - 1].title[:100])
                    for index in range(number, 0, -1)
                ),
            )
        if not 1 <= number <= len(versions):
            raise ValueError("Studio version unavailable")
        self._preview.load_text(_output_preview(versions[number - 1]))
        self._previewed = number

    def clear_preview(self) -> None:
        """A failed or pending read must not leave the previous text visible."""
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
