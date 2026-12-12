"""Keyboard-first review of the exact folder scope in the native Console."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Self

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.widgets import Button, Input, Select, Static

from tldw_chatbook.Chat.console_external_file_access import (
    FolderAccessDecision,
    FolderAccessReview,
    display_value,
)


if TYPE_CHECKING:
    from tldw_chatbook.Chat.console_interrupt_rounds import InterruptRoundHost


class _ReviewSummary(VerticalScroll, can_focus=True):
    """Focusable neutral review surface with native keyboard scrolling."""


_Action = Literal["allow_search", "deny", "pin", "skip"]
# Both compact presets take 11 cells each and the Remove select takes 18.
_INLINE_PRESETS_MIN_WIDTH = 40


class _FolderDecisionButton(Button):
    """Capture the rendered choice before Textual queues its message."""

    DEFAULT_CLASSES = "folder-access-button"

    choice: tuple[FolderAccessReview, object, _Action] | None = None

    class Chosen(Message):
        def __init__(self, choice: tuple[FolderAccessReview, object, _Action]) -> None:
            super().__init__()
            self.choice = choice

    def press(self) -> Self:
        if self.choice is not None and not self.disabled and self.display:
            self._start_active_affect()
            self.post_message(self.Chosen(self.choice))
        return self


class ConsoleFolderAccessReview(Vertical):
    """Stage user-chosen folders and answer one exact live approval."""

    DEFAULT_CLASSES = "ds-approval-card"

    def __init__(self, host: InterruptRoundHost, request_id: str) -> None:
        super().__init__(id="console-folder-access-card")
        self._host = host
        self._request_id = request_id
        self._review: FolderAccessReview | None = None
        self._token: object | None = None
        self.display = False

    def compose(self) -> ComposeResult:
        yield Static("Search folders outside this workspace", id="folder-access-title")
        with _ReviewSummary(
            id="folder-access-summary", classes="approval-row-full-command"
        ):
            yield Static("", markup=False, id="folder-access-details")
        with Horizontal(
            classes="folder-access-controls approval-row-controls folder-selection-controls"
        ):
            yield Input(
                placeholder="Folder path",
                compact=True,
                id="folder-access-path",
                classes="w-fill",
            )
            yield Button(
                "Add",
                compact=True,
                id="folder-access-add",
                classes="folder-access-button",
            )
            yield Button(
                "Browse…",
                compact=True,
                id="folder-access-browse",
                classes="folder-access-button",
            )
        with Horizontal(
            classes=(
                "folder-access-controls approval-row-controls folder-selection-controls "
                "folder-access-presets"
            )
        ):
            yield Button(
                "Documents",
                compact=True,
                id="folder-access-documents",
                classes="folder-access-button",
            )
            yield Button(
                "Downloads",
                compact=True,
                id="folder-access-downloads",
                classes="folder-access-button",
            )
            yield Select(
                [],
                prompt="Remove a folder",
                compact=True,
                disabled=True,
                id="folder-access-remove",
                classes="w-fill",
            )
        with Horizontal(classes="folder-access-controls approval-row-controls"):
            yield _FolderDecisionButton(
                "Allow search and read",
                variant="warning",
                compact=True,
                disabled=True,
                id="folder-access-allow",
            )
            yield _FolderDecisionButton("Deny", compact=True, id="folder-access-deny")

    def on_mount(self) -> None:
        self._show_request()

    def on_resize(self) -> None:
        width = self.content_size.width
        stacked = 0 < width < _INLINE_PRESETS_MIN_WIDTH
        self.query_one(".folder-access-presets").set_class(
            stacked, "folder-access-stacked"
        )
        self.query_one(_ReviewSummary).set_class(stacked, "h-5")

    def on_unmount(self) -> None:
        self._release()

    def set_request(self, request_id: str | None) -> None:
        """Reuse the widget across Console projections, keeping stable edits."""
        if request_id == self._request_id:
            if self._token is None and self.is_mounted:
                self._show_request()
            return
        self._release()
        self._request_id = request_id
        self._review = None
        self.display = False
        if self.is_mounted:
            self._show_request()

    def _release(self) -> None:
        if self._request_id is not None and self._token is not None:
            self._host.release_folder_access_presentation(self._request_id, self._token)
        self._token = None

    def _show_request(self) -> None:
        if self._request_id is None:
            return
        claim = self._host.claim_folder_access_presentation(self._request_id)
        if claim is None:
            return
        self._token, review = claim
        self.query_one("#folder-access-path", Input).clear()
        self._render_review(review)
        self.display = True
        self.call_after_refresh(self.focus_first_decision)

    def focus_first_decision(self) -> None:
        if self.display:
            self.query_one("#folder-access-summary").focus()

    def _render_review(self, review: FolderAccessReview) -> None:
        self._review = review
        selected = (
            "\n".join(display_value(path) for path in review.paths)
            or "Choose folders to review."
        )
        pin = review.operation == "pin"
        if pin:
            lines = [
                f"Future turns in {display_value(review.workspace_name)}",
                "Read-only access to this folder and its subfolders",
                selected,
            ]
            if review.change_review_enabled:
                lines.append(
                    "Change Review can start preparing a local snapshot when this folder is pinned."
                )
        else:
            lines = self._search_lines(review, selected)
        if review.reason:
            lines.append(f"Request\n{review.reason}")
        if review.error:
            lines.insert(0, review.error)
        self.query_one("#folder-access-details", Static).update(Text("\n".join(lines)))
        self.query_one("#folder-access-title", Static).update(
            "Pin a workspace folder" if pin else "Search folders outside this workspace"
        )
        for controls in self.query(".folder-selection-controls"):
            controls.display = not pin
        removal = self.query_one("#folder-access-remove", Select)
        if not pin:
            removal.set_options(
                (Text(display_value(path)), path) for path in review.paths
            )
            removal.disabled = not review.paths
        approve = self.query_one("#folder-access-allow", _FolderDecisionButton)
        approve.label = "Pin folder" if pin else "Allow search and read"
        approve.disabled = not review.paths or (pin and bool(review.error))
        refuse = self.query_one("#folder-access-deny", _FolderDecisionButton)
        refuse.label = "Skip" if pin else "Deny"
        if self._token is not None:
            approve.choice = (review, self._token, "pin" if pin else "allow_search")
            refuse.choice = (review, self._token, "skip" if pin else "deny")

    @staticmethod
    def _search_lines(review: FolderAccessReview, selected: str) -> list[str]:
        if review.approved_paths:
            existing = "\n".join(display_value(path) for path in review.approved_paths)
            folders = f"Add folders\n{selected}\nAlready approved\n{existing}"
        else:
            folders = f"Folders\n{selected}"
        return [
            f"This turn in {display_value(review.workspace_name)}",
            folders,
            "Search names and contents in these folders and their subfolders. "
            "Matches and excerpts go to the model and may be saved in this chat and its enabled traces.",
            f"Destination\n{review.destination}",
        ]

    async def _stage(
        self, review: FolderAccessReview, token: object, paths: tuple[Path, ...]
    ) -> None:
        updated = await asyncio.to_thread(
            self._host.stage_folder_selection,
            review.request_id,
            token,
            paths,
            expected_revision=review.revision,
        )
        if updated is not None and self.is_mounted and self._token is token:
            if self._review is review or self._review.revision < updated.revision:
                self._render_review(updated)

    def picker_callback(self) -> Callable[[Path | None], Awaitable[None]]:
        """Capture the presentation before opening the directory picker."""
        review, token = self._review, self._token

        async def picked(path: Path | None) -> None:
            if path is not None and token is not None and review is not None:
                await self._stage(review, token, (*review.paths, path))

        return picked

    @on(Input.Submitted, "#folder-access-path")
    async def _path_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        await self._add_typed_path()

    async def _add_typed_path(self) -> None:
        field = self.query_one("#folder-access-path", Input)
        review, token = self._review, self._token
        if not field.value or review is None or token is None:
            return
        await self._stage(review, token, (*review.paths, Path(field.value)))
        if self._token is token and self._review is not None and not self._review.error:
            field.clear()

    @on(Select.Changed, "#folder-access-remove")
    async def _remove_selection(self, event: Select.Changed) -> None:
        event.stop()
        review, token = self._review, self._token
        if review is not None and token is not None and event.value in review.paths:
            await self._stage(
                review,
                token,
                tuple(path for path in review.paths if path != event.value),
            )

    @on(Button.Pressed, ".folder-access-controls Button")
    async def _pressed(self, event: Button.Pressed) -> None:
        event.stop()
        review, token = self._review, self._token
        if review is None or token is None:
            return
        button = event.button.id
        if button == "folder-access-add":
            await self._add_typed_path()
        elif button == "folder-access-browse":
            from tldw_chatbook.Third_Party.textual_fspicker import SelectDirectory

            self.app.push_screen(
                SelectDirectory(
                    location=review.paths[-1] if review.paths else Path.home(),
                    title="Add a folder to review",
                ),
                self.picker_callback(),
            )
        elif button in {"folder-access-documents", "folder-access-downloads"}:
            location = (
                "Documents" if button == "folder-access-documents" else "Downloads"
            )
            await self._stage(review, token, (*review.paths, Path.home() / location))

    @on(_FolderDecisionButton.Chosen)
    async def _chosen(self, event: _FolderDecisionButton.Chosen) -> None:
        event.stop()
        review, token, action = event.choice
        if self._review is review and self._token is token:
            await self._answer(review, token, action)

    async def _answer(
        self, review: FolderAccessReview, token: object, action: _Action
    ) -> None:
        decision = FolderAccessDecision(
            review.request_id, review.attempt_id, review.revision, action
        )
        app = self.app
        accepted = await asyncio.to_thread(
            self._host.resolve_folder_access, decision, presentation_token=token
        )
        if accepted:
            if action == "allow_search":
                paths = ", ".join(display_value(path) for path in review.paths)
                app.notify(
                    f"Search and read allowed this turn in {paths}", markup=False
                )
            elif action == "deny":
                app.notify("External folder request denied")
            elif action == "skip":
                app.notify("Folder pin skipped")
            return
        updated = self._host.folder_access_review(review.request_id, token)
        if updated is not None and self.is_mounted and self._token is token:
            self._render_review(updated)
