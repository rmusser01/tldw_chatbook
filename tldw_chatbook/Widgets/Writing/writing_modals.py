"""SafeModalDismissMixin modals for the Writing harness screen."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from rich.text import Text
from textual import events, on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.screen import ModalScreen
from textual.widgets import Button, Input, OptionList, Static
from textual.widgets.option_list import Option

from tldw_chatbook.Widgets.confirmation_dialog import (
    ConfirmationDialog,
    confirm_quit_discarding_edits,
)
from tldw_chatbook.Widgets.detach_safe_text_area import DetachSafeTextArea
from tldw_chatbook.Widgets.modal_dismissal import SafeModalDismissMixin


def _infer_entity_kind(entry: Mapping[str, Any], *, default: str = "item") -> str:
    """Resolve an entity kind label from explicit keys or ``record_type``."""
    explicit = entry.get("entity_type") or entry.get("kind")
    if explicit:
        return str(explicit).strip().lower()
    record_type = str(entry.get("record_type") or "").strip().lower()
    if record_type.startswith("writing_"):
        return record_type.removeprefix("writing_")
    return record_type or default


class WritingQuickJumpModal(SafeModalDismissMixin, ModalScreen[dict[str, Any] | None]):
    """Filterable quick-jump modal across writing projects and structure nodes."""

    SAFE_MODAL_CONTENT = "#writing-quick-jump-dialog"
    BINDINGS = [
        Binding("escape", "request_safe_cancel", "Cancel", show=False),
    ]

    DEFAULT_CSS = """
    WritingQuickJumpModal {
        align: center middle;
        background: $background 70%;
    }

    #writing-quick-jump-dialog {
        width: 72;
        max-width: 94%;
        max-height: 84%;
        height: auto;
        border: round $primary;
        background: $panel;
        padding: 1 2;
    }

    #writing-quick-jump-heading {
        text-style: bold;
        margin-bottom: 1;
    }

    #writing-quick-jump-input {
        width: 100%;
        height: 3;
        margin-bottom: 1;
    }

    #writing-quick-jump-list {
        width: 100%;
        height: 8;
        max-height: 12;
        margin-bottom: 1;
    }

    #writing-quick-jump-empty {
        color: $text-muted;
        display: none;
        margin-bottom: 1;
    }

    #writing-quick-jump-actions {
        width: 100%;
        height: auto;
        align-horizontal: right;
    }

    #writing-quick-jump-actions Button {
        width: auto;
        min-width: 10;
        margin-left: 1;
    }
    """

    def __init__(
        self,
        projects: Sequence[Mapping[str, Any]],
        structure_nodes: Sequence[Mapping[str, Any]],
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._all_items: list[dict[str, Any]] = self._normalize_items(
            projects, structure_nodes
        )
        self._filtered_items: list[dict[str, Any]] = list(self._all_items)

    @staticmethod
    def _normalize_items(
        projects: Sequence[Mapping[str, Any]],
        structure_nodes: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()

        for node in structure_nodes or ():
            data = dict(node)
            kind = _infer_entity_kind(data, default="scene")
            item_id = str(data.get("id") or "")
            if not item_id:
                continue
            key = (kind, item_id)
            if key in seen:
                continue
            seen.add(key)
            data["kind"] = kind
            data["id"] = item_id
            data["title"] = str(data.get("title") or f"Untitled {kind.title()}")
            data.setdefault("breadcrumb", data["title"])
            items.append(data)

        for project in projects or ():
            data = dict(project)
            kind = _infer_entity_kind(data, default="project")
            item_id = str(data.get("id") or "")
            if not item_id:
                continue
            key = (kind, item_id)
            if key in seen:
                continue
            seen.add(key)
            data["kind"] = kind
            data["id"] = item_id
            data["title"] = str(data.get("title") or "Untitled Project")
            data.setdefault("breadcrumb", data["title"])
            items.append(data)

        return items

    def compose(self) -> ComposeResult:
        with Vertical(id="writing-quick-jump-dialog", classes="writing-modal-dialog"):
            yield Static(
                "Switch Project or Scene",
                id="writing-quick-jump-heading",
                classes="writing-modal-heading",
                markup=False,
            )
            yield Input(
                placeholder="Filter by title or path…",
                id="writing-quick-jump-input",
            )
            yield OptionList(id="writing-quick-jump-list")
            yield Static(
                "No matching items.",
                id="writing-quick-jump-empty",
                markup=False,
            )
            with Horizontal(
                id="writing-quick-jump-actions",
                classes="writing-modal-actions",
            ):
                yield Button("Cancel", id="writing-quick-jump-cancel")
                yield Button(
                    "Open",
                    id="writing-quick-jump-open",
                    variant="primary",
                )

    def on_mount(self) -> None:
        self._apply_filter("")
        try:
            self.query_one("#writing-quick-jump-input", Input).focus()
        except NoMatches:
            pass

    @staticmethod
    def _format_option(item: Mapping[str, Any]) -> Text:
        kind = str(item.get("kind") or "item")
        title = str(item.get("title") or "Untitled")
        breadcrumb = str(item.get("breadcrumb") or "")
        line = Text()
        line.append(f"[{kind}] ", style="bold")
        line.append(title)
        if breadcrumb and breadcrumb != title:
            line.append(f"  —  {breadcrumb}", style="dim")
        return line

    def _apply_filter(self, query: str) -> None:
        needle = str(query or "").strip().lower()
        if not needle:
            self._filtered_items = list(self._all_items)
        else:
            self._filtered_items = [
                item
                for item in self._all_items
                if needle
                in (
                    f"{item.get('kind', '')} {item.get('title', '')} "
                    f"{item.get('breadcrumb', '')} {item.get('synopsis') or ''}"
                ).lower()
            ]
        try:
            option_list = self.query_one("#writing-quick-jump-list", OptionList)
        except NoMatches:
            return
        option_list.clear_options()
        for idx, item in enumerate(self._filtered_items):
            option_list.add_option(Option(self._format_option(item), id=str(idx)))
        has_items = bool(self._filtered_items)
        if has_items:
            option_list.highlighted = 0
        try:
            self.query_one("#writing-quick-jump-empty", Static).display = not has_items
            self.query_one("#writing-quick-jump-open", Button).disabled = not has_items
        except NoMatches:
            pass

    def _selected_item(self) -> dict[str, Any] | None:
        if not self._filtered_items:
            return None
        try:
            option_list = self.query_one("#writing-quick-jump-list", OptionList)
            idx = option_list.highlighted
        except NoMatches:
            idx = 0
        if idx is None or idx < 0 or idx >= len(self._filtered_items):
            idx = 0
        return dict(self._filtered_items[idx])

    def _confirm_selected(self) -> None:
        selected = self._selected_item()
        if selected is not None:
            self.dismiss_safe_once(selected)

    @on(Input.Changed, "#writing-quick-jump-input")
    def _handle_filter_changed(self, event: Input.Changed) -> None:
        event.stop()
        self._apply_filter(event.value)

    @on(Input.Submitted, "#writing-quick-jump-input")
    def _handle_filter_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        self._confirm_selected()

    def on_key(self, event: events.Key) -> None:
        """Allow up/down arrows to move option selection directly from the filter input."""
        try:
            filter_input = self.query_one("#writing-quick-jump-input", Input)
            option_list = self.query_one("#writing-quick-jump-list", OptionList)
        except NoMatches:
            return
        if not filter_input.has_focus or not self._filtered_items:
            return
        if event.key == "down":
            event.stop()
            event.prevent_default()
            option_list.action_cursor_down()
        elif event.key == "up":
            event.stop()
            event.prevent_default()
            option_list.action_cursor_up()

    @on(OptionList.OptionSelected, "#writing-quick-jump-list")
    def _handle_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        if 0 <= event.option_index < len(self._filtered_items):
            self.dismiss_safe_once(dict(self._filtered_items[event.option_index]))

    @on(Button.Pressed, "#writing-quick-jump-open")
    def _handle_open_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self._confirm_selected()

    @on(Button.Pressed, "#writing-quick-jump-cancel")
    async def _handle_cancel_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        await self.request_safe_cancel(source="button")


class WritingMetadataModal(SafeModalDismissMixin, ModalScreen[dict[str, Any] | None]):
    """Modal editor for writing project/manuscript/chapter/scene metadata.

    Manuscripts have no ``status`` column in ``LocalWritingService``, so the
    status field is hidden and omitted from the returned dict when
    ``entity_kind == "manuscript"``. Unsaved edits are guarded on Escape,
    Cancel, backdrop click, and app quit (``confirm_quit`` via
    ``confirm_quit_discarding_edits``).
    """

    SAFE_MODAL_CONTENT = "#writing-metadata-dialog"
    BINDINGS = [
        Binding("escape", "request_safe_cancel", "Cancel", show=False),
    ]

    DEFAULT_CSS = """
    WritingMetadataModal {
        align: center middle;
        background: $background 70%;
    }

    #writing-metadata-dialog {
        width: 68;
        max-width: 94%;
        max-height: 92%;
        height: auto;
        border: round $primary;
        background: $panel;
        padding: 1 2;
    }

    #writing-metadata-heading {
        text-style: bold;
    }

    #writing-metadata-fields {
        width: 100%;
        height: auto;
        max-height: 1fr;
    }

    .writing-metadata-label {
        height: 1;
    }

    #writing-metadata-title,
    #writing-metadata-status {
        width: 100%;
        height: 3;
    }

    #writing-metadata-synopsis {
        width: 100%;
        height: 4;
    }

    #writing-metadata-error {
        color: $error;
        display: none;
    }

    #writing-metadata-actions {
        width: 100%;
        height: auto;
        align-horizontal: right;
    }

    #writing-metadata-actions Button {
        width: auto;
        min-width: 10;
        margin-left: 1;
    }
    """

    def __init__(
        self,
        entity_kind: str,
        title: str,
        synopsis: str | None = None,
        status: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.entity_kind = str(entity_kind or "scene").strip().lower()
        self._supports_status = self.entity_kind != "manuscript"
        self._initial_title = str(title or "")
        self._initial_synopsis = str(synopsis or "")
        self._initial_status = str(status or "draft") if self._supports_status else ""
        self._close_prompt_open = False

    def compose(self) -> ComposeResult:
        with Vertical(id="writing-metadata-dialog", classes="writing-modal-dialog"):
            yield Static(
                f"Edit {self.entity_kind.title()} Metadata",
                id="writing-metadata-heading",
                classes="writing-modal-heading",
                markup=False,
            )
            with VerticalScroll(id="writing-metadata-fields", can_focus=False):
                yield Static("Title", classes="writing-metadata-label", markup=False)
                yield Input(
                    value=self._initial_title,
                    placeholder="Enter title…",
                    id="writing-metadata-title",
                )
                yield Static("Synopsis", classes="writing-metadata-label", markup=False)
                yield DetachSafeTextArea(
                    self._initial_synopsis,
                    id="writing-metadata-synopsis",
                    soft_wrap=True,
                    show_line_numbers=False,
                )
                if self._supports_status:
                    yield Static(
                        "Status", classes="writing-metadata-label", markup=False
                    )
                    yield Input(
                        value=self._initial_status,
                        placeholder="draft / in_progress / revised / final",
                        id="writing-metadata-status",
                    )
                yield Static("", id="writing-metadata-error", markup=False)
            with Horizontal(
                id="writing-metadata-actions",
                classes="writing-modal-actions",
            ):
                yield Button("Cancel", id="writing-metadata-cancel")
                yield Button(
                    "Save",
                    id="writing-metadata-save",
                    variant="primary",
                )

    def on_mount(self) -> None:
        try:
            self.query_one("#writing-metadata-title", Input).focus()
        except NoMatches:
            pass

    def _is_dirty(self) -> bool:
        if not self.is_mounted:
            return False
        try:
            current_title = self.query_one("#writing-metadata-title", Input).value
            current_synopsis = self.query_one(
                "#writing-metadata-synopsis", DetachSafeTextArea
            ).text
        except NoMatches:
            return False
        if current_title != self._initial_title or current_synopsis != self._initial_synopsis:
            return True
        if self._supports_status:
            try:
                current_status = self.query_one("#writing-metadata-status", Input).value
            except NoMatches:
                return False
            if current_status != self._initial_status:
                return True
        return False

    def _show_error(self, message: str) -> None:
        try:
            error_widget = self.query_one("#writing-metadata-error", Static)
            error_widget.update(Text(message))
            error_widget.display = bool(message)
        except NoMatches:
            pass

    def _submit(self) -> None:
        try:
            title_input = self.query_one("#writing-metadata-title", Input)
            synopsis_area = self.query_one(
                "#writing-metadata-synopsis", DetachSafeTextArea
            )
        except NoMatches:
            return
        clean_title = title_input.value.strip()
        if not clean_title:
            self._show_error("Title cannot be blank.")
            title_input.focus()
            return

        payload: dict[str, Any] = {
            "title": clean_title,
            "synopsis": synopsis_area.text.strip(),
        }
        if self._supports_status:
            try:
                status_value = self.query_one("#writing-metadata-status", Input).value
            except NoMatches:
                status_value = self._initial_status
            payload["status"] = status_value.strip() or "draft"

        self._show_error("")
        self.dismiss_safe_once(payload)

    @on(Input.Submitted, "#writing-metadata-title")
    @on(Input.Submitted, "#writing-metadata-status")
    def _handle_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        self._submit()

    @on(Button.Pressed, "#writing-metadata-save")
    def _handle_save_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self._submit()

    @on(Button.Pressed, "#writing-metadata-cancel")
    async def _handle_cancel_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        await self.request_safe_cancel(source="button")

    async def _perform_safe_cancel(self, *, source: str) -> None:
        del source
        if self._close_prompt_open:
            return
        if not self._is_dirty():
            self.dismiss_safe_once(None)
            return
        self._close_prompt_open = True

        def _on_confirm(choice: bool | None) -> None:
            self._close_prompt_open = False
            if choice and self.is_mounted:
                self.call_after_refresh(self.dismiss_safe_once_when_on_top, None)

        self.app.push_screen(
            ConfirmationDialog(
                title="Discard metadata changes?",
                message=(
                    f"Your edits to this {self.entity_kind} have not been saved."
                ),
                confirm_label="Discard changes",
                cancel_label="Keep editing",
            ),
            _on_confirm,
        )

    async def confirm_quit(self) -> bool:
        """Guard unsaved metadata edits during the app quit walk (ADR-299)."""
        return not self._is_dirty() or await confirm_quit_discarding_edits(
            self,
            f"Quitting discards unsaved metadata edits to this {self.entity_kind}.",
        )


class WritingVersionsModal(SafeModalDismissMixin, ModalScreen[int | None]):
    """Version snapshot history and optional restore modal."""

    SAFE_MODAL_CONTENT = "#writing-versions-dialog"
    BINDINGS = [
        Binding("escape", "request_safe_cancel", "Cancel", show=False),
    ]

    DEFAULT_CSS = """
    WritingVersionsModal {
        align: center middle;
        background: $background 70%;
    }

    #writing-versions-dialog {
        width: 72;
        max-width: 94%;
        max-height: 84%;
        height: auto;
        border: round $primary;
        background: $panel;
        padding: 1 2;
    }

    #writing-versions-heading {
        text-style: bold;
        margin-bottom: 1;
    }

    #writing-versions-notice {
        color: $warning;
        display: none;
        margin-bottom: 1;
    }

    #writing-versions-list {
        width: 100%;
        height: 8;
        max-height: 10;
        margin-bottom: 1;
    }

    #writing-versions-empty {
        color: $text-muted;
        display: none;
        margin-bottom: 1;
    }

    #writing-versions-preview {
        color: $text-muted;
        height: auto;
        max-height: 4;
        margin-bottom: 1;
    }

    #writing-versions-actions {
        width: 100%;
        height: auto;
        align-horizontal: right;
    }

    #writing-versions-actions Button {
        width: auto;
        min-width: 10;
        margin-left: 1;
    }
    """

    def __init__(
        self,
        entity_title: str,
        versions: Sequence[Mapping[str, Any]],
        *,
        can_restore: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.entity_title = str(entity_title or "Untitled")
        self._versions: list[dict[str, Any]] = [dict(v) for v in (versions or ())]
        self._can_restore = bool(can_restore)

    def compose(self) -> ComposeResult:
        with Vertical(id="writing-versions-dialog", classes="writing-modal-dialog"):
            yield Static(
                f"Versions — {self.entity_title}",
                id="writing-versions-heading",
                classes="writing-modal-heading",
                markup=False,
            )
            yield Static(
                "Restore is unavailable for the active source.",
                id="writing-versions-notice",
                markup=False,
            )
            yield OptionList(id="writing-versions-list")
            yield Static(
                "No saved versions yet.",
                id="writing-versions-empty",
                markup=False,
            )
            yield Static("", id="writing-versions-preview", markup=False)
            with Horizontal(
                id="writing-versions-actions",
                classes="writing-modal-actions",
            ):
                yield Button("Close", id="writing-versions-close")
                yield Button(
                    "Restore",
                    id="writing-versions-restore",
                    variant="primary",
                    disabled=not (self._can_restore and bool(self._versions)),
                )

    @staticmethod
    def _format_version(version: Mapping[str, Any]) -> Text:
        number = version.get("version_number", "?")
        label = str(version.get("label") or "").strip()
        created_at = str(version.get("created_at") or "").strip()
        line = Text()
        line.append(f"v{number}", style="bold")
        if label:
            line.append(f"  {label}")
        if created_at:
            line.append(f"  ({created_at})", style="dim")
        return line

    @staticmethod
    def _version_preview(version: Mapping[str, Any]) -> str:
        payload = version.get("payload")
        if isinstance(payload, Mapping):
            excerpt = str(
                payload.get("content_markdown")
                or payload.get("synopsis")
                or payload.get("title")
                or ""
            ).strip()
            if excerpt:
                return excerpt[:220] + ("…" if len(excerpt) > 220 else "")
        return ""

    def on_mount(self) -> None:
        try:
            self.query_one("#writing-versions-notice", Static).display = (
                not self._can_restore
            )
            option_list = self.query_one("#writing-versions-list", OptionList)
            for idx, version in enumerate(self._versions):
                option_list.add_option(
                    Option(self._format_version(version), id=str(idx))
                )
            has_versions = bool(self._versions)
            self.query_one("#writing-versions-empty", Static).display = (
                not has_versions
            )
            if has_versions:
                option_list.highlighted = 0
                self._update_preview(0)
                option_list.focus()
            else:
                self.query_one("#writing-versions-close", Button).focus()
        except NoMatches:
            pass

    def _update_preview(self, index: int) -> None:
        if not (0 <= index < len(self._versions)):
            return
        try:
            preview = self.query_one("#writing-versions-preview", Static)
            text = self._version_preview(self._versions[index])
            preview.update(Text(text))
            preview.display = bool(text)
        except NoMatches:
            pass

    def _selected_version_number(self) -> int | None:
        if not self._can_restore or not self._versions:
            return None
        try:
            option_list = self.query_one("#writing-versions-list", OptionList)
            idx = option_list.highlighted
        except NoMatches:
            idx = 0
        if idx is None or idx < 0 or idx >= len(self._versions):
            idx = 0
        raw_number = self._versions[idx].get("version_number")
        if raw_number is None:
            return None
        try:
            return int(raw_number)
        except (TypeError, ValueError):
            return None

    @on(OptionList.OptionHighlighted, "#writing-versions-list")
    def _handle_option_highlighted(
        self, event: OptionList.OptionHighlighted
    ) -> None:
        event.stop()
        self._update_preview(event.option_index)

    @on(OptionList.OptionSelected, "#writing-versions-list")
    def _handle_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        if not self._can_restore:
            return
        if 0 <= event.option_index < len(self._versions):
            raw_number = self._versions[event.option_index].get("version_number")
            if raw_number is not None:
                try:
                    self.dismiss_safe_once(int(raw_number))
                except (TypeError, ValueError):
                    pass

    @on(Button.Pressed, "#writing-versions-restore")
    def _handle_restore_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        selected = self._selected_version_number()
        if selected is not None:
            self.dismiss_safe_once(selected)

    @on(Button.Pressed, "#writing-versions-close")
    async def _handle_close_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        await self.request_safe_cancel(source="button")


class WritingTrashModal(SafeModalDismissMixin, ModalScreen[dict[str, Any] | None]):
    """Soft-deleted writing items browser and optional restore modal."""

    SAFE_MODAL_CONTENT = "#writing-trash-dialog"
    BINDINGS = [
        Binding("escape", "request_safe_cancel", "Cancel", show=False),
    ]

    DEFAULT_CSS = """
    WritingTrashModal {
        align: center middle;
        background: $background 70%;
    }

    #writing-trash-dialog {
        width: 72;
        max-width: 94%;
        max-height: 84%;
        height: auto;
        border: round $primary;
        background: $panel;
        padding: 1 2;
    }

    #writing-trash-heading {
        text-style: bold;
        margin-bottom: 1;
    }

    #writing-trash-notice {
        color: $warning;
        display: none;
        margin-bottom: 1;
    }

    #writing-trash-list {
        width: 100%;
        height: 9;
        max-height: 12;
        margin-bottom: 1;
    }

    #writing-trash-empty {
        color: $text-muted;
        display: none;
        margin-bottom: 1;
    }

    #writing-trash-actions {
        width: 100%;
        height: auto;
        align-horizontal: right;
    }

    #writing-trash-actions Button {
        width: auto;
        min-width: 10;
        margin-left: 1;
    }
    """

    def __init__(
        self,
        entries: Sequence[Mapping[str, Any]],
        *,
        can_restore: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._entries: list[dict[str, Any]] = [dict(entry) for entry in (entries or ())]
        self._can_restore = bool(can_restore)

    def compose(self) -> ComposeResult:
        with Vertical(id="writing-trash-dialog", classes="writing-modal-dialog"):
            yield Static(
                "Trash",
                id="writing-trash-heading",
                classes="writing-modal-heading",
                markup=False,
            )
            yield Static(
                "Restoring from Trash is unavailable for the active source.",
                id="writing-trash-notice",
                markup=False,
            )
            yield OptionList(id="writing-trash-list")
            yield Static(
                "Trash is empty.",
                id="writing-trash-empty",
                markup=False,
            )
            with Horizontal(
                id="writing-trash-actions",
                classes="writing-modal-actions",
            ):
                yield Button("Close", id="writing-trash-close")
                yield Button(
                    "Restore",
                    id="writing-trash-restore",
                    variant="primary",
                    disabled=not (self._can_restore and bool(self._entries)),
                )

    @staticmethod
    def _format_entry(entry: Mapping[str, Any]) -> Text:
        kind = _infer_entity_kind(entry, default="item")
        title = str(entry.get("title") or f"Untitled {kind.title()}")
        modified = str(entry.get("last_modified") or "").strip()
        line = Text()
        line.append(f"[{kind}] ", style="bold")
        line.append(title)
        if modified:
            line.append(f"  ({modified})", style="dim")
        return line

    def on_mount(self) -> None:
        try:
            self.query_one("#writing-trash-notice", Static).display = (
                not self._can_restore
            )
            option_list = self.query_one("#writing-trash-list", OptionList)
            for idx, entry in enumerate(self._entries):
                option_list.add_option(Option(self._format_entry(entry), id=str(idx)))
            has_entries = bool(self._entries)
            self.query_one("#writing-trash-empty", Static).display = not has_entries
            if has_entries:
                option_list.highlighted = 0
                option_list.focus()
            else:
                self.query_one("#writing-trash-close", Button).focus()
        except NoMatches:
            pass

    def _selected_entry(self) -> dict[str, Any] | None:
        if not self._can_restore or not self._entries:
            return None
        try:
            option_list = self.query_one("#writing-trash-list", OptionList)
            idx = option_list.highlighted
        except NoMatches:
            idx = 0
        if idx is None or idx < 0 or idx >= len(self._entries):
            idx = 0
        return dict(self._entries[idx])

    @on(OptionList.OptionSelected, "#writing-trash-list")
    def _handle_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        if not self._can_restore:
            return
        if 0 <= event.option_index < len(self._entries):
            self.dismiss_safe_once(dict(self._entries[event.option_index]))

    @on(Button.Pressed, "#writing-trash-restore")
    def _handle_restore_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        selected = self._selected_entry()
        if selected is not None:
            self.dismiss_safe_once(selected)

    @on(Button.Pressed, "#writing-trash-close")
    async def _handle_close_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        await self.request_safe_cancel(source="button")


class WritingNameInputModal(SafeModalDismissMixin, ModalScreen[str | None]):
    """Compact single-line create/rename title modal."""

    SAFE_MODAL_CONTENT = "#writing-name-dialog"
    BINDINGS = [
        Binding("escape", "request_safe_cancel", "Cancel", show=False),
    ]

    DEFAULT_CSS = """
    WritingNameInputModal {
        align: center middle;
        background: $background 70%;
    }

    #writing-name-dialog {
        width: 56;
        max-width: 92%;
        height: auto;
        border: round $primary;
        background: $panel;
        padding: 1 2;
    }

    #writing-name-heading {
        text-style: bold;
        margin-bottom: 1;
    }

    #writing-name-input {
        width: 100%;
        height: 3;
    }

    #writing-name-error {
        color: $error;
        display: none;
        margin-top: 1;
    }

    #writing-name-actions {
        width: 100%;
        height: auto;
        align-horizontal: right;
        margin-top: 1;
    }

    #writing-name-actions Button {
        width: auto;
        min-width: 10;
        margin-left: 1;
    }
    """

    def __init__(
        self,
        prompt_title: str,
        initial_value: str = "",
        *,
        placeholder: str = "Enter title…",
        confirm_label: str = "Confirm",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.prompt_title = str(prompt_title or "Enter Name")
        self._initial_value = str(initial_value or "")
        self._placeholder = str(placeholder or "Enter title…")
        self._confirm_label = str(confirm_label or "Confirm")

    def compose(self) -> ComposeResult:
        with Vertical(id="writing-name-dialog", classes="writing-modal-dialog"):
            yield Static(
                self.prompt_title,
                id="writing-name-heading",
                classes="writing-modal-heading",
                markup=False,
            )
            yield Input(
                value=self._initial_value,
                placeholder=self._placeholder,
                id="writing-name-input",
            )
            yield Static("", id="writing-name-error", markup=False)
            with Horizontal(
                id="writing-name-actions",
                classes="writing-modal-actions",
            ):
                yield Button("Cancel", id="writing-name-cancel")
                yield Button(
                    self._confirm_label,
                    id="writing-name-confirm",
                    variant="primary",
                )

    def on_mount(self) -> None:
        try:
            name_input = self.query_one("#writing-name-input", Input)
            name_input.focus()
            if self._initial_value:
                name_input.action_select_all()
        except NoMatches:
            pass

    def _submit(self) -> None:
        try:
            name_input = self.query_one("#writing-name-input", Input)
        except NoMatches:
            return
        value = name_input.value.strip()
        if not value:
            try:
                error = self.query_one("#writing-name-error", Static)
                error.update(Text("Title cannot be blank."))
                error.display = True
            except NoMatches:
                pass
            name_input.focus()
            return
        self.dismiss_safe_once(value)

    @on(Input.Submitted, "#writing-name-input")
    def _handle_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        self._submit()

    @on(Button.Pressed, "#writing-name-confirm")
    def _handle_confirm_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self._submit()

    @on(Button.Pressed, "#writing-name-cancel")
    async def _handle_cancel_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        await self.request_safe_cancel(source="button")


__all__ = [
    "WritingMetadataModal",
    "WritingNameInputModal",
    "WritingQuickJumpModal",
    "WritingTrashModal",
    "WritingVersionsModal",
]
