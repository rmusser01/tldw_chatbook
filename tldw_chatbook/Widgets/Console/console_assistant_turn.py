"""Presentation-only widgets for one Console Assistant turn."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from time import monotonic

from rich.console import Console
from rich.text import Text
from textual import events
from textual.containers import Horizontal, HorizontalGroup, Vertical
from textual.content import Content
from textual.geometry import Size
from textual.message import Message
from textual.timer import Timer
from textual.widget import Widget
from textual.widgets import Button, Static

from tldw_chatbook.Chat.console_chat_models import (
    CONSOLE_ACTIVITY_STATUSES,
    ConsoleActivityPresentation,
    ConsoleActivityStatus,
    RawCliPresentation,
    console_activity_status_word,
    message_dom_token,
)
from tldw_chatbook.UI.Navigation.surface_swap_guard import finish_removal

_RAW_CLI_ELAPSED_STATES = frozenset({"running", "stopping"})
_RAW_CLI_ELAPSED_TICK_SECONDS = 0.1


class TranscriptButton(Button):
    """A transcript row's button: a click acts without taking focus.

    TASK-47863: a clicked button that kept focus put the transcript's
    single-letter keys in charge, so typing "Projects" after Copy ran ``r``
    Regenerate (a paid call). Typing stays in the composer; Tab still reaches
    the button and Enter presses it.
    """

    FOCUS_ON_CLICK = False


class TranscriptCompositionMixin:
    """Keep native transcript row mounts responsive and avoid repeat layout."""

    async def mount_composed_widgets(self, widgets: list[Widget]) -> None:
        if widgets:
            await asyncio.sleep(0)
            if not self._closing and not self._pruning and self.is_attached:
                await super().mount_composed_widgets(widgets)

    def _size_updated(
        self, size: Size, virtual_size: Size, container_size: Size, layout: bool = True
    ) -> bool:
        # Native layout has already placed these rows. Hidden overflow has no
        # scrollbar transition requiring another parent layout.
        if self.styles.overflow_x == self.styles.overflow_y == "hidden":
            layout = False
        return super()._size_updated(size, virtual_size, container_size, layout)


def raw_cli_status_copy(
    presentation: RawCliPresentation,
    *,
    now: float | None = None,
) -> str:
    """Return explicit, terminal-safe lifecycle copy for a raw command row."""
    labels = {
        "starting": "Starting",
        "running": "Running",
        "stopping": "Stopping…",
        "exited": (
            "Exited"
            if presentation.exit_code is None
            else f"Exited {presentation.exit_code}"
        ),
        "timed_out": "Timed out",
        "cancelled": "Stopped",
        "cleanup_unproven": "Cleanup unproven",
        "failed": "Failed",
    }
    elapsed = presentation.elapsed_seconds
    if (
        presentation.lifecycle_state in _RAW_CLI_ELAPSED_STATES
        and presentation.started_at_monotonic is not None
    ):
        elapsed = max(
            elapsed,
            (monotonic() if now is None else now) - presentation.started_at_monotonic,
        )
    copy = f"{labels[presentation.lifecycle_state]} · {elapsed:.1f}s"
    if (
        presentation.cleanup_proven is False
        and presentation.lifecycle_state not in _RAW_CLI_ELAPSED_STATES
        and presentation.lifecycle_state != "cleanup_unproven"
    ):
        copy += " · Cleanup unproven"
    return copy


def tool_activity_status_copy(presentation: ConsoleActivityPresentation) -> str:
    """Describe actual lifecycle state with execution-only elapsed time.

    Args:
        presentation: Current tool state and execution timing, when available.

    Returns:
        Status text with an elapsed duration only after execution starts.
    """
    label = {"success": "Succeeded", "stopped": "Stopped"}.get(
        presentation.status,
        console_activity_status_word(presentation.status).capitalize(),
    )
    elapsed = presentation.elapsed_seconds
    if (
        presentation.status == "running"
        and presentation.started_at_monotonic is not None
    ):
        elapsed = max(0.0, monotonic() - presentation.started_at_monotonic)
    return f"{label} · {elapsed:.1f}s" if elapsed is not None else label


class ConsoleToolPreview(Static):
    """Literal output preview bounded by painted rows, including its omission hint."""

    def __init__(self, activity_id: str) -> None:
        self._activity_id = activity_id
        self._output = ""
        # The (output, width) the shown lines were wrapped from.
        self._wrapped: tuple[str, int] | None = None
        super().__init__(
            "",
            id=f"console-tool-preview-{message_dom_token(activity_id)}",
            classes="console-tool-preview",
            markup=False,
        )

    def on_click(self, event: events.Click) -> None:
        """Expand the parent tool disclosure when its preview is clicked."""
        event.stop()
        parent = self.parent
        toggle = (
            parent.detail_available
            if isinstance(parent, ConsoleActivityDisclosure)
            else True
        )
        self.post_message(
            ConsoleActivityActivated(self._activity_id, toggle_requested=toggle)
        )

    def set_output(self, output: str) -> None:
        """Rewrap retained output on lifecycle changes without replacing the widget.

        Args:
            output: Literal result text retained for width-dependent wrapping.
        """
        self._output = output
        self._rewrap()

    def on_resize(self, event: events.Resize) -> None:
        """Rewrap the preview using the widget's current content width.

        Args:
            event: Textual's notification that the widget dimensions changed.
        """
        self._rewrap()

    def _rewrap(self) -> None:
        width = max(1, self.content_size.width)
        # The lines are a function of the output and the width alone. Every
        # transcript reconcile sets the output again, and ``update`` asks for
        # a whole-screen layout even for the lines already shown (TASK-40608).
        if self._wrapped == (self._output, width):
            return
        self._wrapped = (self._output, width)
        lines = Text(self._output).wrap(Console(width=width), width, overflow="fold")
        if len(lines) > 3:
            hint = Text(f"… {len(lines) - 2} more lines — expand")
            hint.truncate(width, overflow="ellipsis")
            lines = list(lines[:2]) + [hint]
        self.update(Content("\n".join(line.plain for line in lines)))


class ConsoleActivityActivated(Message):
    """Request selection and, when available, disclosure-state toggling."""

    def __init__(self, activity_message_id: str, *, toggle_requested: bool) -> None:
        self.message_id = activity_message_id
        self.toggle_requested = toggle_requested
        super().__init__()

    @property
    def activity_message_id(self) -> str:
        """Backward-compatible alias for the canonical original message ID."""
        return self.message_id


class ConsoleActivityHeader(Horizontal):
    """Focusable literal-text header for one Assistant activity marker."""

    can_focus = True

    def __init__(
        self,
        activity_message_id: str,
        label: str,
        status: ConsoleActivityStatus,
        *,
        expanded: bool = False,
        expandable: bool = False,
        selected: bool = False,
        raw_cli_presentation: RawCliPresentation | None = None,
        tool_presentation: ConsoleActivityPresentation | None = None,
    ) -> None:
        self.activity_message_id = activity_message_id
        self.label = label
        self.status = status
        self.expanded = expanded
        self.expandable = expandable
        self.selected = selected
        self.raw_cli_presentation = raw_cli_presentation
        self.tool_presentation = tool_presentation
        self._raw_cli_elapsed_timer: Timer | None = None
        self.label_widget = Static(
            self._label_content(),
            id=f"console-activity-label-{message_dom_token(activity_message_id)}",
            classes="console-activity-label",
            markup=False,
        )
        self.status_widget = Static(
            self._status_content(),
            id=f"console-activity-status-{message_dom_token(activity_message_id)}",
            classes="console-activity-status",
            markup=False,
        )
        super().__init__(
            self.label_widget,
            self.status_widget,
            id=f"console-activity-header-{message_dom_token(activity_message_id)}",
            classes="console-activity-header",
        )
        self._sync_classes()

    def _label_content(self) -> Content:
        """Build the flexible literal label without interpreting its text."""
        chevron = ""
        if self.expandable:
            chevron = "▾ " if self.expanded else "▸ "
        return Content(f"{chevron}{self.label}")

    def _status_content(self) -> Content:
        """Build the fixed terminal-status copy kept separate from the label."""
        if self.raw_cli_presentation is not None:
            return Content(f"· {raw_cli_status_copy(self.raw_cli_presentation)}")
        if self.tool_presentation is not None:
            return Content(f"· {tool_activity_status_copy(self.tool_presentation)}")
        return Content(f"· {console_activity_status_word(self.status)}")

    @property
    def renderable(self) -> Content:
        """Retain the former combined-text inspection seam for callers/tests."""
        return Content(f"{self._label_content().plain} {self._status_content().plain}")

    def on_mount(self) -> None:
        """Own the elapsed repaint cadence for this command activity row."""
        self._sync_raw_cli_timer()

    def _tick_raw_cli_elapsed(self) -> None:
        if self.raw_cli_presentation is not None or self.tool_presentation is not None:
            # Elapsed repaint of a `height: 1` CSS-pinned row: while the text
            # keeps its length nothing can move, so skip the screen reflow
            # (the 21692/21595 Static.update layout=True default). A tool
            # row's status is as wide as its text, so a longer text (9.9s ->
            # 10.0s) needs the one layout. `sync_header` does not provide it:
            # it skips copy the row already shows, which is what this tick
            # has just written (TASK-40608).
            status = self._status_content()
            shown = self.status_widget.content
            resized = (
                not isinstance(shown, Content)
                or shown.cell_length != status.cell_length
            )
            self.status_widget.update(status, layout=resized)

    def _sync_raw_cli_timer(self) -> None:
        timer = self._raw_cli_elapsed_timer
        active = (
            self.raw_cli_presentation is not None
            and self.raw_cli_presentation.lifecycle_state in _RAW_CLI_ELAPSED_STATES
            and self.raw_cli_presentation.started_at_monotonic is not None
        )
        active = active or (
            self.tool_presentation is not None
            and self.tool_presentation.status == "running"
        )
        if active and timer is None:
            self._raw_cli_elapsed_timer = self.set_interval(
                _RAW_CLI_ELAPSED_TICK_SECONDS,
                self._tick_raw_cli_elapsed,
            )
        elif active:
            timer.resume()
        elif timer is not None:
            timer.stop()
            self._raw_cli_elapsed_timer = None

    def _sync_classes(self) -> None:
        self.status_widget.set_class(
            self.tool_presentation is not None, "console-activity-status-tool"
        )
        self.set_class(self.selected, "console-activity-header-selected")
        self.set_class(self.expanded, "console-activity-header-expanded")
        self.set_class(self.expandable, "console-activity-header-expandable")
        for status in CONSOLE_ACTIVITY_STATUSES:
            self.status_widget.set_class(
                self.status == status,
                f"console-activity-status-{status}",
            )

    def sync_header(
        self,
        label: str,
        status: ConsoleActivityStatus,
        *,
        expanded: bool,
        expandable: bool,
        selected: bool,
        raw_cli_presentation: RawCliPresentation | None = None,
        tool_presentation: ConsoleActivityPresentation | None = None,
    ) -> None:
        """Project transcript-owned disclosure state onto this header."""
        self.label = label
        self.status = status
        self.expanded = expanded
        self.expandable = expandable
        self.selected = selected
        self.raw_cli_presentation = raw_cli_presentation
        self.tool_presentation = tool_presentation
        self._sync_classes()
        # Every transcript reconcile re-applies each activity row, and
        # ``Static.update`` asks for a whole-screen layout even for the copy
        # it already shows: 16-19 layout passes of a turn came from the
        # 0.2 s tick alone (TASK-40608, measured 2026-11-23).
        label = self._label_content()
        shown = self.label_widget.content
        if not isinstance(shown, Content) or shown != label or shown.spans != label.spans:
            self.label_widget.update(label)
        status = self._status_content()
        shown = self.status_widget.content
        if not isinstance(shown, Content) or shown != status or shown.spans != status.spans:
            self.status_widget.update(status)
        self._sync_raw_cli_timer()

    def _activate(self) -> None:
        self.post_message(
            ConsoleActivityActivated(
                self.activity_message_id,
                toggle_requested=self.expandable,
            )
        )

    def on_click(self, event: events.Click) -> None:
        event.stop()
        self.focus()
        self._activate()

    def on_key(self, event: events.Key) -> None:
        if event.key not in {"enter", "space"}:
            return
        event.stop()
        event.prevent_default()
        self._activate()


class ConsoleActivityDisclosure(Vertical):
    """Externally controlled disclosure for one structured activity marker."""

    def __init__(
        self,
        activity_message_id: str,
        label: str,
        status: ConsoleActivityStatus,
        *,
        expanded: bool = False,
        selected: bool = False,
        action_widgets: Iterable[Widget] = (),
        detail_widgets: Iterable[Widget] = (),
        detail_available: bool | None = None,
        raw_cli_presentation: RawCliPresentation | None = None,
        tool_presentation: ConsoleActivityPresentation | None = None,
    ) -> None:
        self.activity_message_id = activity_message_id
        self.label = label
        self.status = status
        self.expanded = expanded
        self.selected = selected
        self.raw_cli_presentation = raw_cli_presentation
        self.tool_presentation = tool_presentation
        action_children = tuple(action_widgets)
        detail_children = tuple(detail_widgets)
        self._has_actions = bool(action_children)
        self.detail_available = (
            bool(detail_children) if detail_available is None else detail_available
        )
        self._has_detail = bool(detail_children)
        self.header = ConsoleActivityHeader(
            activity_message_id,
            label,
            status,
            expanded=expanded,
            expandable=self.detail_available,
            selected=selected,
            raw_cli_presentation=raw_cli_presentation,
            tool_presentation=tool_presentation,
        )
        self.feedback_notice = Static("", classes="console-approval-feedback", markup=False)
        self.preview = ConsoleToolPreview(activity_message_id)
        self.approval_button = TranscriptButton(
            "Review approval",
            id=f"console-tool-approval-{message_dom_token(activity_message_id)}",
            classes="console-tool-approval",
        )
        # TASK-47866: a written file's Open / Reveal, labelled per file and host.
        self._file_labels: tuple[str, str, str] | None = None
        self.file_buttons = tuple(
            TranscriptButton(
                "",
                id=f"console-written-file-{verb}-{message_dom_token(activity_message_id)}",
                classes="console-tool-approval console-written-file-action",
            )
            for verb in ("open", "reveal")
        )
        self.file_actions = HorizontalGroup(
            *self.file_buttons, classes="console-written-file-actions"
        )
        self.action_stack = Vertical(
            *action_children,
            id=f"console-activity-actions-{message_dom_token(activity_message_id)}",
            classes="console-activity-action-stack",
        )
        self.detail_stack = Vertical(
            *detail_children,
            id=f"console-activity-detail-{message_dom_token(activity_message_id)}",
            classes="console-activity-detail-stack",
        )
        super().__init__(
            self.header,
            *(
                (
                    self.feedback_notice,
                    self.preview,
                    self.file_actions,
                    self.approval_button,
                )
                if tool_presentation
                else ()
            ),
            self.action_stack,
            self.detail_stack,
            id=f"console-activity-disclosure-{message_dom_token(activity_message_id)}",
            classes="console-activity-disclosure",
        )
        self._sync_visibility()

    def _sync_visibility(self) -> None:
        self.set_class(self.selected, "console-activity-disclosure-selected")
        self.set_class(self.expanded, "console-activity-disclosure-expanded")
        tool = self.tool_presentation
        from tldw_chatbook.Chat.console_approval_feedback import (
            format_approval_feedback,
        )

        feedback = (
            format_approval_feedback(tool.approval_feedback, tool_status=tool.status)
            if tool is not None and tool.approval_feedback is not None
            else ""
        )
        shown = self.feedback_notice.content
        if not isinstance(shown, str) or shown != feedback:  # As in sync_header.
            self.feedback_notice.update(feedback)
        self.feedback_notice.display = bool(feedback)
        self.preview.display = bool(
            tool is not None and tool.result_preview is not None and not self.expanded
        )
        written = tool.written_path if tool is not None else ""
        if written:
            self.preview.set_output(f"Wrote {written}")  # Hash and size: details.
        elif tool is not None and tool.result_preview is not None:
            self.preview.set_output(tool.result_preview or "Completed — no output")
        if written and (self._file_labels or ("",))[0] != written:
            from tldw_chatbook.Utils import file_manager_reveal as launcher

            self._file_labels = (
                written,
                launcher.open_label(written),
                launcher.file_manager_reveal_label(),
            )
        labels = self._file_labels[1:] if written and self._file_labels else ("", "")
        for button, label in zip(self.file_buttons, labels, strict=True):
            if str(button.label) != label:
                button.label = label
            button.display = bool(label)
        self.file_actions.display = any(labels)
        self.approval_button.display = bool(
            tool is not None and tool.status == "awaiting_approval"
        )
        self.action_stack.display = self.selected and self._has_actions
        self.detail_stack.display = self.expanded and self._has_detail

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        """Reach the existing approval card without adding a second decision surface."""
        if event.button is self.approval_button:
            event.stop()
            await self.app.run_action("screen.review_pending_approval")
        elif event.button in self.file_buttons and self._file_labels:
            event.stop()
            opening = event.button is self.file_buttons[0]
            path = self._file_labels[0]
            self.run_worker(
                lambda: self._launch_written_file(path, opening),
                thread=True,
                group="console-written-file",
                exit_on_error=False,
            )

    def _launch_written_file(self, path: str, opening: bool) -> None:
        """Re-check, then open or reveal one written file (worker thread)."""
        import os
        from pathlib import Path

        from tldw_chatbook.Utils import file_manager_reveal as launcher

        found = launcher.existing_regular_file([path])
        message = f"That file is no longer there: {path}"
        if found and os.path.realpath(found) != path:
            # Stored resolved at the write: a link swapped in since then
            # (on the file or a folder above it) points somewhere else.
            found, message = "", f"That file changed since it was written: {path}"
        if found:
            try:
                launch = (
                    launcher.open_file if opening else launcher.reveal_in_file_manager
                )
                done = launch(Path(found))
            except Exception:  # noqa: BLE001 -- ValueError, OSError, TimeoutExpired
                done = False
            message = "" if done else f"Couldn't {'open' if opening else 'show'} {path}"
        if message:
            self.app.call_from_thread(
                self.app.notify, message, severity="warning", markup=False
            )

    async def replace_detail_widgets(self, detail_widgets: Iterable[Widget]) -> None:
        """Replace lazy detail children without replacing the disclosure."""

        def detail_is_live() -> bool:
            return (
                not self._closing
                and not self._pruning
                and self.is_attached
                and self.detail_stack.parent is self
                and not self.detail_stack._closing
                and not self.detail_stack._pruning
                and self.detail_stack.is_attached
            )

        if not detail_is_live():
            return
        replacements = tuple(detail_widgets)
        if self.detail_stack.children:
            await finish_removal(self.detail_stack.remove_children())
            if not detail_is_live():
                return
        if replacements:
            await self.detail_stack.mount(*replacements)
            if not detail_is_live():
                return
        self._has_detail = bool(replacements)
        self.header.sync_header(
            self.label,
            self.status,
            expanded=self.expanded,
            expandable=self.detail_available,
            selected=self.selected,
        )
        self._sync_visibility()

    def sync_state(self, *, expanded: bool, selected: bool) -> None:
        """Apply transcript-owned selection and expansion state in place."""
        self.expanded = expanded
        self.selected = selected
        self.header.sync_header(
            self.label,
            self.status,
            expanded=expanded,
            expandable=self.detail_available,
            selected=selected,
            raw_cli_presentation=self.raw_cli_presentation,
            tool_presentation=self.tool_presentation,
        )
        self._sync_visibility()

    def sync_activity(
        self,
        label: str,
        status: ConsoleActivityStatus,
        *,
        expanded: bool,
        selected: bool,
        raw_cli_presentation: RawCliPresentation | None = None,
        tool_presentation: ConsoleActivityPresentation | None = None,
    ) -> None:
        """Apply new structured copy and transcript-owned state in place."""
        self.label = label
        self.status = status
        self.expanded = expanded
        self.selected = selected
        self.raw_cli_presentation = raw_cli_presentation
        self.tool_presentation = tool_presentation
        self.header.sync_header(
            label,
            status,
            expanded=expanded,
            expandable=self.detail_available,
            selected=selected,
            raw_cli_presentation=raw_cli_presentation,
            tool_presentation=tool_presentation,
        )
        self._sync_visibility()


class ConsoleAssistantTurnWidget(TranscriptCompositionMixin, Vertical):
    """Stable Assistant header/activity/answer/adjunct presentation shell."""

    def __init__(
        self,
        assistant_message_id: str,
        header_widget: Widget,
        activity_widgets: Iterable[Widget],
        answer_widget: Widget,
        adjunct_widgets: Iterable[Widget] = (),
    ) -> None:
        self.assistant_message_id = assistant_message_id
        self.header_widget = header_widget
        self.answer_widget = answer_widget
        activities = tuple(activity_widgets)
        adjuncts = tuple(adjunct_widgets)
        self.activity_stack = (
            self._build_stack(*activities, activity=True) if activities else None
        )
        self.adjunct_stack = (
            self._build_stack(*adjuncts, activity=False) if adjuncts else None
        )
        children = [header_widget]
        if self.activity_stack is not None:
            children.append(self.activity_stack)
        children.append(answer_widget)
        if self.adjunct_stack is not None:
            children.append(self.adjunct_stack)
        super().__init__(
            *children,
            id=f"console-assistant-turn-{message_dom_token(assistant_message_id)}",
            classes="console-assistant-turn",
        )

    def _build_stack(self, *children: Widget, activity: bool) -> Vertical:
        kind = "activity" if activity else "adjunct"
        slot = "activities" if activity else "adjuncts"
        return Vertical(
            *children,
            id=f"console-assistant-{slot}-{message_dom_token(self.assistant_message_id)}",
            classes=f"console-assistant-{kind}-stack",
        )

    async def mount_stack_children(self, *children: Widget, activity: bool) -> Vertical:
        """Attach the owned stack with its first content in native display order."""
        stack = self.activity_stack if activity else self.adjunct_stack
        if stack is None:
            stack = self._build_stack(activity=activity)
            if activity:
                self.activity_stack = stack
            else:
                self.adjunct_stack = stack
        if stack.parent is self:
            await stack.mount(*children)
        else:
            for child in children:
                stack.compose_add_child(child)
            await self.mount(stack, before=self.answer_widget if activity else None)
        return stack

    async def replace_activity_widgets(
        self, activity_widgets: Iterable[Widget]
    ) -> None:
        """Replace only mounted activity children, retaining turn identity."""
        replacements = tuple(activity_widgets)
        if self.activity_stack is not None and self.activity_stack.children:
            await self.activity_stack.remove_children()
        if replacements:
            await self.mount_stack_children(*replacements, activity=True)
