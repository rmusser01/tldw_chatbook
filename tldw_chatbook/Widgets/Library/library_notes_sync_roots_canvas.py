"""Flat, message-only lasting-sync root management and recovery canvas."""

from __future__ import annotations

from typing import Any

from textual import on
from textual.app import ComposeResult, ScreenStackError
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches, QueryError
from textual.message import Message
from textual.widgets import Button, Static

from tldw_chatbook.Library.library_shell_state import back_cue_label
from tldw_chatbook.Library.library_notes_lasting_sync_state import (
    LastingSyncRootRow,
    LibraryNotesLastingSyncSnapshot,
)
from tldw_chatbook.Widgets.Library.library_adaptive_reader_shell import (
    LIBRARY_ADAPTIVE_READER_GRIP_CLASS,
)
from tldw_chatbook.Widgets.Library.library_canvas_sync import PostRecomposeCallback
from tldw_chatbook.Widgets.Library.library_note_import_canvas import (
    _disabled_action_label,
)


class LibraryNotesSyncRootsCanvas(PostRecomposeCallback, Vertical):
    """Render path-free roots with explicit, contextual next actions."""

    class RootActionRequested(Message):
        def __init__(self, root_id: str, action: str) -> None:
            super().__init__()
            self.root_id = root_id
            self.action = action

    class PageRequested(Message):
        def __init__(self, delta: int) -> None:
            super().__init__()
            self.delta = delta

    class BackRequested(Message):
        pass

    class ReceiptsRetryRequested(Message):
        """TASK-34000.30 (N-19): re-read every sync folder's write history."""

    def __init__(
        self, snapshot: LibraryNotesLastingSyncSnapshot, **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.snapshot = snapshot
        self.add_class("library-notes-lasting-sync-canvas")

    def compose(self) -> ComposeResult:
        yield Static(
            "Library notes · Manage sync folders",
            id="notes-sync-roots-authority",
            classes="destination-section",
            markup=False,
        )
        yield Static(
            self.snapshot.status_line,
            id="notes-sync-roots-status",
            classes="library-notes-lasting-status",
            markup=False,
        )
        if self.snapshot.import_review_required:
            yield Static(
                "At startup, some file links could not be added. Notes remain "
                "available in Notes; review folder setup before syncing.",
                id="notes-sync-import-review-warning",
                classes="library-notes-lasting-status",
                markup=False,
            )
        with VerticalScroll(id="notes-sync-roots-body"):
            if not self.snapshot.roots:
                yield Static(
                    f"No lasting sync folders. Nearest valid action: {back_cue_label('Notes')}.",
                    classes="destination-purpose",
                    markup=False,
                )
            for index, root in enumerate(self.snapshot.roots):
                with Vertical(
                    id=f"notes-sync-root-row-{index}",
                    classes="library-notes-sync-root-row",
                ):
                    yield Static(
                        root.display_name,
                        classes="destination-section",
                        markup=False,
                    )
                    yield Static(
                        " · ".join(
                            part
                            for part in (
                                root.status_label,
                                root.failure,
                                f"Next: {root.next_action_label}",
                            )
                            if part
                        ),
                        classes="library-notes-sync-root-status",
                        markup=False,
                    )
                    with Vertical(classes="library-notes-sync-root-actions"):
                        yield from self._compose_root_actions(index, root)
            if self.snapshot.root_page_count > 1:
                yield Static(
                    f"Page {self.snapshot.root_page} of {self.snapshot.root_page_count}",
                    id="notes-sync-roots-page-status",
                    markup=False,
                )
                with Horizontal(classes="ds-toolbar"):
                    yield Button(
                        "Previous",
                        id="notes-sync-roots-page-previous",
                        classes="library-canvas-action",
                        compact=True,
                        disabled=self.snapshot.root_page <= 1,
                    )
                    yield Button(
                        "Next",
                        id="notes-sync-roots-page-next",
                        classes="library-canvas-action",
                        compact=True,
                        disabled=self.snapshot.root_page
                        >= self.snapshot.root_page_count,
                    )
            # task-32534 AC#3: lasting sync writes on its own; before this
            # section a completed write left no trace anywhere in the app.
            yield Static(
                "Receipts",
                id="notes-sync-receipts-heading",
                classes="destination-section",
                markup=False,
            )
            # TASK-34000.30 (N-19): a history that could not be read is said
            # to be unreadable, with a way to read it again; "No writes yet"
            # is the case where every folder's history WAS read, and before
            # the first read the section says it is reading.
            unreadable = self.snapshot.write_receipts_unreadable
            if unreadable:
                yield Static(
                    f"Couldn't read sync history for {unreadable} "
                    f"{'folder' if unreadable == 1 else 'folders'}.",
                    id="notes-sync-receipts-unreadable",
                    classes="library-disabled-reason",
                    markup=False,
                )
                yield Button(
                    "Retry",
                    id="notes-sync-receipts-retry",
                    classes="library-canvas-action",
                    compact=True,
                )
            elif (
                not self.snapshot.write_receipts
                and not self.snapshot.write_receipts_read
            ):
                yield Static(
                    "Reading sync history…",
                    id="notes-sync-receipts-reading",
                    classes="destination-purpose",
                    markup=False,
                )
            elif not self.snapshot.write_receipts:
                yield Static(
                    # Fix round 1 (Minor 4): no "when you open this list" --
                    # Receipts are also re-read on Retry, a row change and a
                    # settled runtime.
                    "No writes yet. When sync writes a file or a note, it is "
                    "listed here.",
                    id="notes-sync-receipts-empty",
                    classes="destination-purpose",
                    markup=False,
                )
            for receipt in self.snapshot.write_receipts:
                yield Static(
                    f"{receipt.when} · {receipt.effect} · "
                    f"{receipt.relative_path} · {receipt.note_title}",
                    classes="library-notes-sync-receipt-row",
                    markup=False,
                )
        yield Static(
            "Retarget/Disconnect unavailable — not in this release; "
            "nothing on disk or in Notes changes.",
            id="notes-sync-disconnect-copy",
            classes="library-disabled-reason",
            markup=False,
        )
        with Horizontal(id="notes-sync-roots-pinned-actions", classes="ds-toolbar"):
            yield Button(
                back_cue_label("Notes"),
                id="notes-sync-roots-back",
                classes="library-canvas-action",
                compact=True,
            )

    def _compose_root_actions(
        self, index: int, root: LastingSyncRootRow
    ) -> ComposeResult:
        """Put the runtime-declared contextual action before management."""

        # task-32534 AC#1 (fix round 1): a refusal names the action to offer,
        # but never the root's real state -- ``status`` keeps gating the
        # controls the canvas must not offer at all (a disconnected folder
        # cannot be checked, a passive one cannot be paused).
        next_action = root.failed_action or root.next_action
        check_blocked = root.status in {"offline", "passive"}
        actions: list[tuple[str, str, bool, str | None]] = [
            (
                "check",
                "○ Check changes" if check_blocked else "Check changes",
                check_blocked,
                "the folder is disconnected"
                if root.status == "offline"
                else "another Chatbook has this folder open"
                if root.status == "passive"
                else None,
            )
        ]
        if next_action == "review_changes":
            actions.append(("review", "Review", False, None))
        if next_action == "review_migration":
            actions.append(("migration", "Review migration", False, None))
        if root.status == "paused" or next_action == "resume_sync":
            actions.append(("resume", "Resume", False, None))
        elif root.status not in {"passive", "offline"}:
            actions.append(("pause", "Pause", False, None))
        if next_action == "resolve_cleanup" or root.status in {
            "failed",
            "partial",
            "needs_attention",
        }:
            actions.append(("recover", "Recovery", False, None))
        actions.extend(
            (
                # task-32545 AC#1: the reason was tooltip-only, so the
                # control said "○" and nothing else.
                (
                    "retarget",
                    "○ Retarget",
                    True,
                    "not in this release",
                ),
                (
                    "disconnect",
                    "○ Disconnect",
                    True,
                    "not in this release",
                ),
            )
        )
        primary_action = {
            "sync_now": "check",
            "review_changes": "review",
            "review_migration": "migration",
            "resume_sync": "resume",
            "resolve_cleanup": "recover",
            "reconnect_folder": "retarget",
            "review_settings": "retarget",
        }.get(next_action)
        actions.sort(key=lambda action: action[0] != primary_action)
        for action, label, disabled, tooltip in actions:
            yield self._action_button(
                index,
                root.root_id,
                action,
                _disabled_action_label(label, disabled=disabled, reason=tooltip or ""),
                disabled=disabled,
                tooltip=tooltip,
                primary=action == primary_action,
            )

    @staticmethod
    def _action_button(
        index: int,
        root_id: str,
        action: str,
        label: str,
        *,
        disabled: bool = False,
        tooltip: str | None = None,
        primary: bool = False,
    ) -> Button:
        """Use a page-local DOM token; the opaque root stays in ``name``."""

        button = Button(
            label,
            name=root_id,
            id=f"notes-sync-root-{action}-{index}",
            classes=(
                "library-canvas-action console-action-primary"
                if primary
                else "library-canvas-action"
            ),
            compact=True,
            disabled=disabled,
            tooltip=tooltip,
        )
        return button

    def focus_first_safe_control(self) -> None:
        """Focus the primary actionable control on Manage sync folders."""
        if not self.is_attached:
            return
        try:
            screen = self.screen
        except (ScreenStackError, NoMatches, QueryError):
            return
        for selector in (
            ".console-action-primary",
            "#notes-sync-root-check-0",
            "#notes-sync-roots-body Button",
            "#notes-sync-roots-back",
        ):
            for widget in self.query(selector):
                if widget.is_mounted and widget.display and not widget.disabled:
                    screen.set_focus(widget)
                    return

    def sync_state(self, snapshot: LibraryNotesLastingSyncSnapshot) -> None:
        focused = None
        if self.is_attached:
            try:
                focused = self.screen.focused
            except (ScreenStackError, NoMatches, QueryError):
                focused = None
        focused_id = (
            focused.id
            if focused is not None
            and focused.id
            and (focused is self or self in focused.ancestors)
            else None
        )
        should_restore = (
            focused is None
            or not focused.is_attached
            or focused.has_class(LIBRARY_ADAPTIVE_READER_GRIP_CLASS)
            or focused is self
            or self in focused.ancestors
        )
        self.snapshot = snapshot
        self.refresh(recompose=True)
        if should_restore and self.is_attached:
            self.queue_default_after_recompose(
                lambda: self._restore_focus_after_sync(focused_id)
            )

    def _restore_focus_after_sync(self, preferred_id: str | None) -> None:
        """Restore focus onto the roots canvas if recompose stranded it."""
        if not self.is_attached or not self.is_mounted:
            return
        try:
            screen = self.screen
        except (ScreenStackError, NoMatches, QueryError):
            return
        focused = screen.focused
        if (
            focused is not None
            and focused.is_attached
            and not focused.has_class(LIBRARY_ADAPTIVE_READER_GRIP_CLASS)
            and not (self in focused.ancestors and focused.disabled)
        ):
            return
        if preferred_id:
            for widget in self.query(f"#{preferred_id}"):
                if widget.is_mounted and widget.display and not widget.disabled:
                    screen.set_focus(widget)
                    return
            if preferred_id == "notes-sync-receipts-retry":
                for widget in self.query("#notes-sync-roots-back"):
                    if widget.is_mounted and widget.display and not widget.disabled:
                        screen.set_focus(widget)
                        return
        self.focus_first_safe_control()

    @on(Button.Pressed)
    def _button_pressed(self, event: Button.Pressed) -> None:
        button_id = event.button.id or ""
        if button_id == "notes-sync-roots-back":
            self.post_message(self.BackRequested())
            return
        if button_id == "notes-sync-roots-page-previous":
            self.post_message(self.PageRequested(-1))
            return
        if button_id == "notes-sync-roots-page-next":
            self.post_message(self.PageRequested(1))
            return
        if button_id == "notes-sync-receipts-retry":
            self.post_message(self.ReceiptsRetryRequested())
            return
        prefix = "notes-sync-root-"
        if not button_id.startswith(prefix):
            return
        action = button_id.removeprefix(prefix).rsplit("-", 1)[0]
        self.post_message(self.RootActionRequested(event.button.name or "", action))


__all__ = ["LibraryNotesSyncRootsCanvas"]
