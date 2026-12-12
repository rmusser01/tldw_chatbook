"""Review a local extract or edit a literal, versioned Studio output."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from typing import Any

from loguru import logger
from textual import on, work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Select, Static, TextArea

from ...Research_Workspace import ResearchWorkspaceController
from ...Research_Workspace.studio_deck import DeckMedia
from ...Research_Workspace.studio_drafts import (
    KIND_LABELS,
    MAX_DRAFT_SOURCES,
    DraftUnavailable,
    generate_studio_draft,
)
from ...Research_Workspace.studio_files import (
    FILE_LABELS,
    FORMATS,
    read_import,
    save_copy,
)
from ...Utils.input_validation import strict_json_loads
from ...Widgets.confirmation_dialog import ConfirmationDialog
from ...Widgets.modal_dismissal import SafeModalDismissMixin
from ...Workspaces.research_studio import ResearchStudioStore, StudioArtifact
from .studio_slide_media import MediaChoice, SlideMedia


OUTPUT_LABELS = {**FILE_LABELS, **KIND_LABELS}


class StudioEditor(SafeModalDismissMixin, ModalScreen[str | None]):
    """Keep drafts in the captured workspace. Slide media commits independently."""

    BINDINGS = [Binding("escape", "request_safe_cancel", "Cancel", show=False)]
    SAFE_MODAL_CONTENT = "#research-studio-editor"

    def __init__(
        self,
        controller: ResearchWorkspaceController,
        store: ResearchStudioStore,
        saved: StudioArtifact | None,
    ) -> None:
        super().__init__()
        self._controller = controller
        self._capture = controller.capture_request()
        self._store = store
        self._saved = saved
        self._media = (
            SlideMedia()
            if saved
            and saved.artifact_type == "slides"
            and saved.file
            and saved.file["mime_type"] == "application/json"
            else None
        )
        self._media_result: str | None = None
        self._source_ids = saved.source_ids if saved else ()
        self._metadata = saved.metadata if saved else {}
        self._data = saved.data if saved else {}
        self._initial = (
            saved.title if saved else "",
            saved.content if saved else "",
            self._json(self._data),
        )
        self._busy = False

    @staticmethod
    def _json(data: dict) -> str:
        return json.dumps(data, ensure_ascii=False, indent=2) if data else ""

    def compose(self) -> ComposeResult:
        saved = self._saved
        title, content, data = self._initial
        with Vertical(id="research-studio-editor"):
            yield Static(
                "Edit Studio output" if saved else "New Studio output",
                classes="dialog-title",
            )
            with VerticalScroll(id="research-studio-fields"):
                with Horizontal(classes="h-1"):
                    yield Select(
                        [(label, kind) for kind, label in OUTPUT_LABELS.items()],
                        value=saved.artifact_type if saved else "summary",
                        allow_blank=False,
                        disabled=bool(saved),
                        compact=True,
                        id="research-studio-kind",
                        classes="w-fill h-1",
                    )
                    if not saved:
                        yield Button(
                            "Generate draft",
                            id="research-studio-generate",
                            compact=True,
                        )
                yield Static(
                    self._sources(), id="research-studio-sources", markup=False
                )
                yield Input(
                    title,
                    placeholder="Output title",
                    id="research-studio-title",
                    classes="settings-compact-input" if self._media else "form-input",
                    max_length=1024,
                )
                with Vertical(id="research-studio-file", classes="h-auto"):
                    yield Static("", id="research-studio-format", markup=False)
                    if saved and saved.file:
                        yield Static(
                            f"{saved.file['display_name']} · {saved.file['size_bytes']:,} bytes",
                            id="research-studio-file-info",
                            markup=False,
                        )
                        if self._media:
                            with Horizontal(classes="research-studio-toolbar h-1"):
                                yield Input(
                                    placeholder="Folder for copies (absolute path)",
                                    id="research-studio-folder",
                                    classes="settings-compact-input",
                                )
                                yield Button(
                                    "Save deck copy",
                                    id="research-studio-export",
                                    compact=True,
                                )
                            yield self._media
                        else:
                            yield Input(
                                placeholder="Folder for a copy (absolute path)",
                                id="research-studio-folder",
                                classes="form-input",
                            )
                            yield Button(
                                "Save a copy", id="research-studio-export", compact=True
                            )
                    yield Input(
                        placeholder="Replacement file path (optional)"
                        if saved
                        else "Original file path (absolute)",
                        id="research-studio-import",
                        classes="form-input",
                    )
                yield TextArea(
                    content,
                    placeholder="Type or paste text here",
                    id="research-studio-content",
                    classes="form-textarea h-9",
                )
                with Vertical(id="research-studio-study", classes="h-auto"):
                    yield Static(
                        "Study data (JSON) · Edit separately from the text above."
                    )
                    yield TextArea(
                        data, id="research-studio-data", classes="form-textarea h-7"
                    )
            yield Static("", id="research-studio-status", markup=False)
            with Horizontal(id="research-studio-actions", classes="dialog-buttons"):
                if saved:
                    yield Button("Remove", id="research-studio-remove", variant="error")
                yield Button("Cancel", id="research-studio-cancel")
                yield Button("Save", id="research-studio-save", variant="primary")

    def on_mount(self) -> None:
        self.query_one("#research-studio-study").display = bool(self._initial[2])
        self._show_format()
        if self._media and self._saved:
            self._set_busy(True, "Reading slide media…")
            self._load_media(self._saved)

    @on(Select.Changed, "#research-studio-kind")
    def _show_format(self) -> None:
        kind = str(self.query_one("#research-studio-kind", Select).value)
        extended = kind in FILE_LABELS
        self.query_one("#research-studio-file").display = extended
        self.query_one("#research-studio-sources").display = (
            bool(self._saved) or not extended
        )
        if extended:
            self.query_one("#research-studio-format", Static).update(
                f"{FORMATS[kind]} · up to 128 MiB"
            )
        if not self._saved:
            self.query_one("#research-studio-generate").display = (
                not extended and not self._source_ids
            )
        self.query_one("#research-studio-content", TextArea).placeholder = (
            "Optional description or transcript"
            if extended
            else "Type or paste text here"
        )

    @on(Button.Pressed, "#research-studio-export")
    @on(Button.Pressed, "#research-studio-media-export")
    def export(self, event: Button.Pressed) -> None:
        if self._busy or not self._saved or not self._saved.file or not self._current():
            return
        selected = None
        if event.button.id == "research-studio-media-export":
            selected = self._media.selected if self._media else None
            if selected is None:
                return
        folder = self.query_one("#research-studio-folder", Input).value
        if not folder.strip():
            self._set_busy(False, "Enter a destination folder for the saved file.")
            self.query_one("#research-studio-folder").focus()
            return
        self._set_busy(True, "Saving a copy…")
        self._export(folder, self._saved, selected)

    @work(group="studio-export", exclusive=True)
    async def _export(
        self, folder: str, saved: StudioArtifact, selected: MediaChoice | None
    ) -> None:
        if not self._current() or not saved.file:
            return
        workspace_id = self._capture.ref.workspace_id
        try:
            if selected:
                slide, index, name = selected
                deck = DeckMedia(self._store, workspace_id, saved)
                data = await asyncio.to_thread(deck.read, slide, index)
            else:
                name = saved.file["display_name"]
                data = await asyncio.to_thread(
                    self._store.read_file,
                    workspace_id,
                    saved.id,
                    expected_version=saved.version,
                )
            if not self._current():
                return
            await asyncio.to_thread(save_copy, folder, name, data)
            message = "Saved a copy in the selected folder."
        except FileExistsError:
            message = "File already exists. Choose another folder."
        except (ValueError, OSError, sqlite3.Error, RuntimeError):
            message = "Check the folder and reopen the latest Studio version."
        if self._current():
            self._set_busy(False, message)

    @work(group="studio-media-load", exclusive=True)
    async def _load_media(self, saved: StudioArtifact) -> None:
        if not self._media or not self._current():
            return
        try:
            deck = DeckMedia(self._store, self._capture.ref.workspace_id, saved)
            slides = await asyncio.to_thread(deck.slides)
        except (ValueError, OSError, sqlite3.Error, RuntimeError):
            if self._current():
                self._media.disabled = True
                self._set_busy(
                    False,
                    "Could not read slide media. Reopen the latest Studio version.",
                )
            return
        if self._current():
            self._media.show_slides(slides)
            self._set_busy(False, "Slide media saved." if self._media_result else "")

    @on(Button.Pressed, "#research-studio-media-link")
    @on(Button.Pressed, "#research-studio-media-remove")
    def edit_media(self, event: Button.Pressed) -> None:
        """Capture the target before confirmation. Keep all unsaved text in the editor."""
        if self._busy or not self._media or not self._saved or not self._current():
            return
        if self.query_one("#research-studio-import", Input).value:
            self._set_busy(
                False, "Save or clear the replacement deck before editing media."
            )
            return
        slide, saved = self._media.slide, self._saved
        if slide is None:
            return
        if event.button.id == "research-studio-media-link":
            path = self._media.path.value
            if not path.strip():
                self._set_busy(False, "Enter an image or narration file path.")
                self._media.path.focus()
                return
            self._set_busy(True, "Linking slide media…")
            self._write_media(saved, slide, path=path)
            return
        item = self._media.selected
        if not item:
            return

        def confirmed(accepted: bool | None) -> None:
            if accepted and not self._busy and self._current():
                self._set_busy(True, "Unlinking slide media…")
                self._write_media(saved, slide, remove=item.media_index)

        self.app.push_screen(
            ConfirmationDialog(
                f"Unlink from slide {slide + 1}?",
                f"Remove {item.name} from this slide and save the presentation?",
                confirm_label="Unlink",
            ),
            callback=confirmed,
        )

    @work(group="studio-media-write", exclusive=True)
    async def _write_media(
        self,
        saved: StudioArtifact,
        slide: int,
        *,
        path: str = "",
        remove: int | None = None,
    ) -> None:
        if not self._current():
            return
        try:
            deck = DeckMedia(self._store, self._capture.ref.workspace_id, saved)
            if remove is not None:
                updated = await asyncio.to_thread(deck.remove, slide, remove)
            else:
                file = await asyncio.to_thread(read_import, path, slide_media=True)
                if not self._current():
                    return
                updated = await asyncio.to_thread(deck.link, slide, **file)
        except (ValueError, OSError, sqlite3.Error, RuntimeError):
            if self._current():
                self._set_busy(
                    False,
                    "Could not unlink media. Reopen the latest Studio version."
                    if remove is not None
                    else "Check the file (5 MiB image, 50 MiB audio) or reopen the latest Studio version.",
                )
            return
        if self._current():
            self._media_committed(updated, path)

    def _media_committed(self, saved: StudioArtifact, path: str) -> None:
        """Pin subsequent actions to the new revision without reloading draft fields."""
        self._saved = saved
        self._media_result = saved.id
        if self._media and self._media.path.value == path:
            self._media.path.value = ""
        if saved.file:
            self.query_one("#research-studio-file-info", Static).update(
                f"{saved.file['display_name']} · {saved.file['size_bytes']:,} bytes"
            )
        self.query_one("#research-studio-cancel", Button).label = "Close"
        self._load_media(saved)

    def _sources(self) -> str:
        if not self._source_ids:
            return (
                "No linked sources."
                if self._saved
                else f"Generate on device from the first {MAX_DRAFT_SOURCES} selected, ready "
                "source excerpts, or paste text without linking sources."
            )
        details = self._metadata.get("sourceDetails", ())
        names = [row["title"] for row in details if row.get("title")]
        return f"Linked sources ({len(self._source_ids)})" + (
            " · " + ", ".join(names) if names else ""
        )

    def _fields(self) -> tuple[str, str, str]:
        return (
            self.query_one("#research-studio-title", Input).value,
            self.query_one("#research-studio-content", TextArea).text,
            self.query_one("#research-studio-data", TextArea).text,
        )

    def _set_busy(self, busy: bool, status: str) -> None:
        self._busy = busy
        self.query_one("#research-studio-fields").disabled = busy
        self.query_one("#research-studio-actions").disabled = busy
        self.query_one("#research-studio-status", Static).update(status)

    def _current(self) -> bool:
        if not self.is_mounted:
            return False
        if self._controller.is_current_request(self._capture):
            return True
        self._set_busy(False, "Workspace changed. Cancel and reopen Studio.")
        return False

    @on(Button.Pressed, "#research-studio-generate")
    def generate(self) -> None:
        """Require a blank draft so generation cannot replace user text."""
        if self._busy or not self._current():
            return
        title, body, data = self._fields()
        if body or data:
            self._set_busy(
                False, "Open a new output to generate without replacing this draft."
            )
            return
        kind = str(self.query_one("#research-studio-kind", Select).value)
        self._set_busy(True, "Reading selected source excerpts on this device…")
        self._generate(kind, title)

    @work(group="studio-generate", exclusive=True)
    async def _generate(self, kind: str, title: str) -> None:
        if not self._current():
            return
        try:
            draft = await generate_studio_draft(self._controller, kind)
        except DraftUnavailable as exc:
            if self._current():
                self._set_busy(False, str(exc))
            return
        except Exception as exc:
            logger.warning(
                "Studio could not read local sources: {}", type(exc).__name__
            )
            if self._current():
                self._set_busy(
                    False, "Could not read local sources. Refresh Sources and retry."
                )
            return
        if not self._current():
            return
        self._source_ids = draft["source_ids"]
        self._metadata = draft["metadata"]
        self._data = draft["data"]
        self.query_one("#research-studio-sources", Static).update(self._sources())
        self.query_one("#research-studio-title", Input).value = title or draft["title"]
        self.query_one("#research-studio-content", TextArea).load_text(draft["content"])
        self.query_one("#research-studio-data", TextArea).load_text(
            self._json(draft["data"])
        )
        self.query_one("#research-studio-study").display = bool(draft["data"])
        self.query_one("#research-studio-kind").disabled = True
        self.query_one("#research-studio-generate").display = False
        self._set_busy(False, "Extractive draft · Review before saving to Studio.")
        self.query_one("#research-studio-content").focus()

    @on(Button.Pressed, "#research-studio-save")
    def save(self) -> None:
        if self._busy or not self._current():
            return
        if self._media and self._media.path.value:
            self._set_busy(
                False, "Link the media file or clear its path before saving."
            )
            self._media.path.focus()
            return
        title, content, data_text = self._fields()
        kind = str(self.query_one("#research-studio-kind", Select).value)
        path = (
            self.query_one("#research-studio-import", Input).value
            if kind in FILE_LABELS
            else ""
        )
        if kind in FILE_LABELS and (
            not title.strip() or (not path.strip() and not self._saved)
        ):
            self._set_busy(False, "Enter a title and an original file path.")
            return
        if not title.strip() or (kind not in FILE_LABELS and not content.strip()):
            self._set_busy(False, "Enter a title and output text to save.")
            return
        try:
            data = strict_json_loads(data_text) if data_text else {}
            if not isinstance(data, dict) or not self._data.keys() <= data.keys():
                raise ValueError
        except ValueError:
            self._set_busy(False, "Keep the saved study fields in a valid JSON object.")
            return
        if not self._same_sources(data):
            self._set_busy(
                False, "Keep the original source references in the study data."
            )
            return
        edits = dict(title=title, content=content, data=data)
        if not self._saved:
            edits.update(
                artifact_type=self.query_one("#research-studio-kind", Select).value,
                source_ids=self._source_ids,
                metadata=self._metadata,
            )
        self._set_busy(True, "Saving…")
        self._write(edits, path)

    def _same_sources(self, data: dict) -> bool:
        """Preserve associations when the question text or answers change."""

        def question_sources(items: list) -> dict:
            return {
                index: row["sourceMediaId"]
                for index, row in enumerate(items)
                if isinstance(row, dict) and row.get("sourceMediaId") is not None
            }

        questions = data.get("questions", [])
        return (
            isinstance(questions, list)
            and data.get("sourceMediaIds") == self._data.get("sourceMediaIds")
            and question_sources(questions)
            == question_sources(self._data.get("questions", []))
        )

    @on(Button.Pressed, "#research-studio-remove")
    def remove_output(self) -> None:
        if self._busy or not self._saved or not self._current():
            return

        def confirmed(accepted: bool | None) -> None:
            if accepted and not self._busy and self._current():
                self._set_busy(True, "Removing…")
                self._write(None)

        self.app.push_screen(
            ConfirmationDialog(
                "Remove output from Studio?",
                f"Remove “{self._saved.title}” and discard unsaved edits? "
                "Studio sync also removes this output on linked devices. Sources stay in the workspace.",
                confirm_label="Remove",
            ),
            callback=confirmed,
        )

    @work(group="studio-write", exclusive=True)
    async def _write(self, edits: dict[str, Any] | None, path: str = "") -> None:
        if not self._current():
            return
        workspace_id = self._capture.ref.workspace_id
        try:
            if edits and path:
                edits.update(await asyncio.to_thread(read_import, path))
                if not self._current():
                    return
            if self._saved:
                method = self._store.delete if edits is None else self._store.update
                result = await asyncio.to_thread(
                    method,
                    workspace_id,
                    self._saved.id,
                    expected_version=self._saved.version,
                    **(edits or {}),
                )
            elif edits:
                result = await asyncio.to_thread(
                    self._store.create, workspace_id, **edits
                )
            else:
                return
        except (ValueError, OSError, sqlite3.Error, RuntimeError, TypeError):
            if self._current():
                self._set_busy(
                    False,
                    "Check the file path, format, size and current Studio version."
                    if path
                    else "Could not save changes. Check the content and linked sources, "
                    "or copy your edits and reopen the latest version.",
                )
            return
        self.dismiss_safe_once_when_on_top(result.id if result else "")

    @on(Button.Pressed, "#research-studio-cancel")
    async def cancel_edit(self) -> None:
        await self.request_safe_cancel(source="button")

    async def _perform_safe_cancel(self, *, source: str) -> None:
        if self._busy:
            return
        if (
            self._fields() == self._initial
            and not self.query_one("#research-studio-import", Input).value
            and not (self._media and self._media.path.value)
        ):
            self.dismiss_safe_once(self._media_result)
            return
        self.app.push_screen(
            ConfirmationDialog(
                "Discard unsaved changes?",
                "Unsaved edits will be lost. Saved media changes will remain."
                if self._media_result
                else "Your edits will be lost.",
                confirm_label="Discard",
                cancel_label="Keep editing",
            ),
            callback=lambda accepted: (
                self.dismiss_safe_once(self._media_result) if accepted else None
            ),
        )
