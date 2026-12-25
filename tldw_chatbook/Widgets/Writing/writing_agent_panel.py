"""Minimal streaming editorial assistant & helper inbox sidepanel for the Writing harness."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.message import Message
from textual.widgets import Button, Input, OptionList, Static
from textual.widgets.option_list import Option

from tldw_chatbook.UI.Writing_Modules.writing_helper_models import (
    HELPER_KIND_LABELS,
    format_helper_preview_markdown,
)

if TYPE_CHECKING:
    from tldw_chatbook.UI.Writing_Modules.writing_assistant_controller import (
        WritingChatTurn,
    )

PanelMode = Literal["chat", "inbox"]
PanelSubZone = Literal["agent", "agent_inbox_list", "agent_inbox_detail"]
InboxAction = Literal[
    "save",
    "copy",
    "retry",
    "cancel",
    "mark_done",
    "discard",
    "delete",
    "expand",
]

_ACTIVE_INBOX_STATUSES: frozenset[str] = frozenset(
    {"ready", "queued", "running", "failed", "interrupted", "cancelled"}
)
_STATUS_GLYPHS: dict[str, str] = {
    "ready": "●",
    "queued": "◌",
    "running": "◌",
    "failed": "!",
    "interrupted": "!",
    "cancelled": "!",
    "saved": "✓",
}
_MAX_INBOX_ROW_TITLE_CHARS: int = 21


def _format_inbox_row_label(job: Mapping[str, Any]) -> Text:
    """Format a compact, markup-safe OptionList label fitting the 38-col sidepanel."""
    status = str(job.get("status") or "").strip().lower()
    kind = str(job.get("kind") or "custom").strip().lower()
    glyph = _STATUS_GLYPHS.get(status, "·")
    kind_label = HELPER_KIND_LABELS.get(kind, kind.replace("_", " ").title())
    raw_title = " ".join(
        str(job.get("title") or job.get("prompt") or "Untitled").split()
    )
    if len(raw_title) > _MAX_INBOX_ROW_TITLE_CHARS:
        short_title = raw_title[: _MAX_INBOX_ROW_TITLE_CHARS - 1].rstrip() + "…"
    else:
        short_title = raw_title
    label = Text()
    label.append(f"{glyph} ", style="bold")
    label.append(f"{kind_label}: ", style="bold")
    label.append(short_title)
    return label


class WritingAgentPanel(Vertical):
    """Slim streaming assistant & background helper inbox sidepanel for Writing Workbench.

    Switches cleanly between two modes via ``#writing-agent-mode-bar``:

    * **Chat** (default): provider label, inline unavailability notice, scrollable
      scene transcript, 2-row reply actions, and single-line composer input.
    * **Inbox**: keyboard-navigable list of active background helper jobs (with
      collapsible ``Saved (M)`` section) and a compact detail sub-view with
      2-row status-aware actions. Pressing ``Esc`` in Inbox detail returns to
      Inbox list; pressing ``Esc`` in Inbox list or Chat emits
      ``ReturnToEditorRequested``.
    """

    can_focus = True

    BINDINGS = [
        Binding("escape", "return_to_editor", "Back to editor", show=False),
        Binding("j", "inbox_move_down", "Next job", show=False),
        Binding("k", "inbox_move_up", "Previous job", show=False),
        Binding("e", "inbox_expand", "Expand job", show=False),
    ]

    class PromptSubmitted(Message):
        """Emitted when the user submits a non-empty prompt from the composer."""

        def __init__(self, prompt: str) -> None:
            super().__init__()
            self.prompt = prompt

    class ClearRequested(Message):
        """Emitted when the user requests clearing the current scene's thread."""

    class CopyLastReplyRequested(Message):
        """Emitted when the user requests copying the latest assistant reply."""

        def __init__(self, text: str) -> None:
            super().__init__()
            self.text = text

    class OpenInConsoleRequested(Message):
        """Emitted when the user requests handing the scene and thread to Console."""

    class ReturnToEditorRequested(Message):
        """Emitted when ``Esc`` is pressed to return focus to the prose editor."""

    class PanelModeChanged(Message):
        """Emitted when the sidepanel switches between Chat and Inbox list/detail."""

        def __init__(self, mode: PanelMode, sub_zone: PanelSubZone) -> None:
            super().__init__()
            self.mode: PanelMode = mode
            self.sub_zone: PanelSubZone = sub_zone

    class InboxJobActionRequested(Message):
        """Emitted when the user triggers an action on a selected Inbox helper job."""

        def __init__(self, job_id: str, action: InboxAction) -> None:
            super().__init__()
            self.job_id = job_id
            self.action: InboxAction = action

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.add_class("writing-agent-panel")
        self._provider_label: str = "Writing Assistant"
        self._block_reason: str | None = None
        self._project_available: bool = True
        self._turns: list[WritingChatTurn] = []
        self._streaming: bool = False
        self._stream_chunks: list[str] = []
        self._stream_error: str | None = None
        self._last_assistant_reply: str = ""

        # Inbox UI state
        self._panel_mode: PanelMode = "chat"
        self._inbox_jobs: list[dict[str, Any]] = []
        self._target_labels: dict[str, str] = {}
        self._duplicate_warnings: dict[str, str] = {}
        self._save_disabled_reasons: dict[str, str] = {}
        self._show_saved: bool = False
        self._selected_job_id: str | None = None
        self._detail_primary_action: InboxAction | None = None
        self._detail_secondary_action: InboxAction | None = None
        self._detail_danger_action: InboxAction | None = None

    def compose(self) -> ComposeResult:
        with Horizontal(
            id="writing-agent-mode-bar",
            classes="writing-agent-mode-bar",
        ):
            yield Button(
                "Chat",
                id="writing-agent-tab-chat",
                classes="writing-agent-mode-tab -writing-active",
            )
            yield Button(
                "Inbox",
                id="writing-agent-tab-inbox",
                classes="writing-agent-mode-tab",
            )
        with Vertical(
            id="writing-agent-chat-view",
            classes="writing-agent-chat-view",
        ):
            yield Static(
                self._provider_label,
                id="writing-agent-provider",
                classes="writing-agent-provider",
                markup=False,
            )
            yield Static(
                "",
                id="writing-agent-notice",
                classes="writing-agent-notice",
                markup=False,
            )
            with VerticalScroll(
                id="writing-agent-transcript",
                classes="writing-agent-transcript",
                can_focus=True,
            ):
                yield Static(
                    "",
                    id="writing-agent-transcript-body",
                    classes="writing-agent-transcript-body",
                    markup=False,
                )
            with Vertical(
                id="writing-agent-actions",
                classes="writing-agent-actions",
            ):
                with Horizontal(
                    id="writing-agent-actions-primary",
                    classes="writing-agent-actions-row",
                ):
                    yield Button(
                        "Copy reply",
                        id="writing-agent-copy",
                        classes="writing-agent-action-btn",
                        disabled=True,
                    )
                    yield Button(
                        "Clear",
                        id="writing-agent-clear",
                        classes="writing-agent-action-btn",
                    )
                with Horizontal(
                    id="writing-agent-actions-secondary",
                    classes="writing-agent-actions-row",
                ):
                    yield Button(
                        "Open in Console",
                        id="writing-agent-handoff",
                        classes="writing-agent-action-btn",
                    )
            yield Input(
                placeholder="Ask about this scene…",
                id="writing-agent-composer",
                classes="writing-agent-composer",
            )
        with Vertical(
            id="writing-agent-inbox-view",
            classes="writing-agent-inbox-view",
        ) as inbox_view:
            inbox_view.display = False
            with Vertical(
                id="writing-inbox-list-view",
                classes="writing-inbox-list-view",
            ):
                yield Static(
                    "No helper jobs yet.\nUse Ctrl+G h to dispatch one.",
                    id="writing-inbox-empty",
                    classes="writing-inbox-empty",
                    markup=False,
                )
                yield OptionList(
                    id="writing-inbox-list",
                    classes="writing-inbox-list",
                )
                yield Button(
                    "Saved (0)",
                    id="writing-inbox-toggle-saved",
                    classes="writing-inbox-toggle-saved",
                )
            with Vertical(
                id="writing-inbox-detail-view",
                classes="writing-inbox-detail-view",
            ) as detail_view:
                detail_view.display = False
                yield Static(
                    "",
                    id="writing-inbox-detail-header",
                    classes="writing-inbox-detail-header",
                    markup=False,
                )
                yield Static(
                    "",
                    id="writing-inbox-detail-target",
                    classes="writing-inbox-detail-target",
                    markup=False,
                )
                yield Static(
                    "",
                    id="writing-inbox-detail-notice",
                    classes="writing-inbox-detail-notice",
                    markup=False,
                )
                with VerticalScroll(
                    id="writing-inbox-detail-scroll",
                    classes="writing-inbox-detail-scroll",
                    can_focus=True,
                ):
                    yield Static(
                        "",
                        id="writing-inbox-detail-body",
                        classes="writing-inbox-detail-body",
                        markup=False,
                    )
                with Vertical(
                    id="writing-inbox-actions",
                    classes="writing-inbox-actions",
                ):
                    with Horizontal(
                        id="writing-inbox-actions-primary",
                        classes="writing-agent-actions-row",
                    ):
                        yield Button(
                            "Save",
                            id="writing-inbox-action-primary",
                            classes="writing-agent-action-btn",
                        )
                        yield Button(
                            "Expand",
                            id="writing-inbox-action-expand",
                            classes="writing-agent-action-btn",
                        )
                    with Horizontal(
                        id="writing-inbox-actions-secondary",
                        classes="writing-agent-actions-row",
                    ):
                        yield Button(
                            "Copy",
                            id="writing-inbox-action-secondary",
                            classes="writing-agent-action-btn",
                        )
                        yield Button(
                            "Discard",
                            id="writing-inbox-action-danger",
                            classes="writing-agent-action-btn",
                        )

    def on_mount(self) -> None:
        self._sync_provider_widgets()
        self._sync_copy_button()
        self._render_transcript()
        self._sync_panel_mode()
        self._render_inbox_list()
        self._render_inbox_detail()

    def check_action(
        self, action: str, parameters: tuple[object, ...]
    ) -> bool | None:
        del parameters
        if action in {"inbox_move_down", "inbox_move_up"}:
            return self.active_sub_zone() == "agent_inbox_list"
        if action == "inbox_expand":
            return self.active_sub_zone() == "agent_inbox_detail"
        return True

    def active_sub_zone(self) -> PanelSubZone:
        """Return the active ADR-299 focus sub-zone inside the sidepanel."""
        if self._panel_mode == "chat":
            return "agent"
        if self._selected_job_id is not None:
            return "agent_inbox_detail"
        return "agent_inbox_list"

    def set_panel_mode(self, mode: PanelMode, *, focus: bool = False) -> None:
        """Switch the sidepanel between ``"chat"`` and ``"inbox"`` modes."""
        target_mode: PanelMode = "inbox" if mode == "inbox" else "chat"
        prev_mode = self._panel_mode
        prev_zone = self.active_sub_zone()
        self._panel_mode = target_mode
        self._sync_panel_mode()
        if focus:
            self._focus_active_view()
        new_zone = self.active_sub_zone()
        if self._panel_mode != prev_mode or new_zone != prev_zone:
            self.post_message(self.PanelModeChanged(self._panel_mode, new_zone))

    def set_inbox_jobs(
        self,
        jobs: Sequence[Mapping[str, Any]],
        *,
        target_labels: Mapping[str, str] | None = None,
        duplicate_warnings: Mapping[str, str] | None = None,
        save_disabled_reasons: Mapping[str, str] | None = None,
    ) -> None:
        """Update the Inbox job list, ready badge count, and detail view metadata."""
        self._inbox_jobs = [
            dict(job)
            for job in (jobs or ())
            if str(job.get("status") or "").strip().lower() != "discarded"
        ]
        self._target_labels = {
            str(k): str(v) for k, v in (target_labels or {}).items()
        }
        self._duplicate_warnings = {
            str(k): str(v) for k, v in (duplicate_warnings or {}).items()
        }
        self._save_disabled_reasons = {
            str(k): str(v) for k, v in (save_disabled_reasons or {}).items()
        }

        closed_missing = False
        if self._selected_job_id is not None:
            if self._find_job(self._selected_job_id) is None:
                self._selected_job_id = None
                closed_missing = True

        had_panel_focus = self._contains_focus()
        self._render_inbox_list()
        self._sync_panel_mode()
        self._render_inbox_detail()
        if closed_missing and self._panel_mode == "inbox":
            if had_panel_focus:
                self._focus_active_view()
            self.post_message(self.PanelModeChanged("inbox", "agent_inbox_list"))

    def open_inbox_detail(self, job_id: str) -> bool:
        """Open a job in the Inbox detail sub-view; returns ``False`` if not found."""
        job_key = str(job_id or "")
        if not job_key or self._find_job(job_key) is None:
            return False
        prev_mode = self._panel_mode
        prev_zone = self.active_sub_zone()
        self._panel_mode = "inbox"
        self._selected_job_id = job_key
        self._sync_panel_mode()
        self._render_inbox_detail(reset_scroll=True)
        if self.is_mounted:
            try:
                self.query_one("#writing-inbox-detail-scroll", VerticalScroll).focus()
            except NoMatches:
                pass
        new_zone = self.active_sub_zone()
        if self._panel_mode != prev_mode or new_zone != prev_zone:
            self.post_message(self.PanelModeChanged(self._panel_mode, new_zone))
        return True

    def close_inbox_detail(self) -> None:
        """Return from Inbox detail sub-view to the Inbox job list."""
        was_detail = self._selected_job_id is not None
        self._selected_job_id = None
        self._sync_panel_mode()
        if self._panel_mode == "inbox":
            self._focus_active_view()
            if was_detail:
                self.post_message(
                    self.PanelModeChanged("inbox", "agent_inbox_list")
                )

    def focus_composer(self) -> None:
        """Focus the prompt composer input (or the panel when composer is blocked)."""
        if not self.is_mounted:
            return
        try:
            composer = self.query_one("#writing-agent-composer", Input)
        except NoMatches:
            self.focus()
            return
        if composer.disabled:
            self.focus()
        else:
            composer.focus()

    def set_project_available(self, available: bool) -> None:
        """Track whether a writing project exists so provider refreshes cannot re-enable an empty composer."""
        self._project_available = bool(available)
        self._sync_provider_widgets()

    def set_provider_status(self, label: str, block_reason: str | None) -> None:
        """Update the provider header and optional unavailability notice.

        Args:
            label: Human-readable provider/model display label.
            block_reason: Inline notice explaining why sending is unavailable,
                or ``None`` when ready.
        """
        clean_label = str(label or "").strip() or "Writing Assistant"
        clean_reason = str(block_reason).strip() if block_reason else None
        self._provider_label = clean_label
        self._block_reason = clean_reason or None
        self._sync_provider_widgets()

    def render_thread(self, turns: Sequence[WritingChatTurn]) -> None:
        """Replace the displayed transcript with ``turns`` and reset stream state.

        Args:
            turns: Ordered conversation turns for the active scene.
        """
        self._turns = list(turns)
        self._streaming = False
        self._stream_chunks.clear()
        self._stream_error = None
        self._last_assistant_reply = self._find_last_assistant_reply(self._turns)
        self._sync_copy_button()
        self._render_transcript()

    def begin_assistant_stream(self) -> None:
        """Enter streaming state for a new assistant reply."""
        self._streaming = True
        self._stream_chunks = []
        self._stream_error = None
        self._render_transcript()

    def append_stream_chunk(self, chunk: str) -> None:
        """Append a streamed text chunk to the active assistant reply."""
        if not self._streaming:
            self._streaming = True
            self._stream_error = None
        if chunk:
            self._stream_chunks.append(str(chunk))
            self._render_transcript()

    def finish_assistant_stream(self, error: str | None = None) -> None:
        """Finalize the active assistant stream with optional error feedback.

        Args:
            error: Readable error message if streaming failed; keeps the
                previous completed reply intact for copying.
        """
        streamed = "".join(self._stream_chunks)
        self._streaming = False
        self._stream_chunks = []
        if error:
            self._stream_error = str(error).strip() or "Assistant request failed."
        else:
            self._stream_error = None
            if streamed:
                from tldw_chatbook.UI.Writing_Modules.writing_assistant_controller import (
                    WritingChatTurn,
                )

                self._turns.append(WritingChatTurn(role="assistant", content=streamed))
                self._last_assistant_reply = streamed
        self._sync_copy_button()
        self._render_transcript()

    def last_assistant_reply(self) -> str:
        """Return the latest completed assistant reply text, or ``""``."""
        return self._last_assistant_reply

    def action_return_to_editor(self) -> None:
        """Step back from Inbox detail to Inbox list, or return focus to the editor."""
        if self._panel_mode == "inbox" and self._selected_job_id is not None:
            self.close_inbox_detail()
            return
        self.post_message(self.ReturnToEditorRequested())

    def action_inbox_move_down(self) -> None:
        """Move Inbox list highlight down one row."""
        if self.active_sub_zone() != "agent_inbox_list":
            return
        try:
            opt_list = self.query_one("#writing-inbox-list", OptionList)
        except NoMatches:
            return
        if opt_list.option_count > 0:
            opt_list.action_cursor_down()

    def action_inbox_move_up(self) -> None:
        """Move Inbox list highlight up one row."""
        if self.active_sub_zone() != "agent_inbox_list":
            return
        try:
            opt_list = self.query_one("#writing-inbox-list", OptionList)
        except NoMatches:
            return
        if opt_list.option_count > 0:
            opt_list.action_cursor_up()

    def action_inbox_expand(self) -> None:
        """Request expanding the selected Inbox job into the full review modal."""
        if self.active_sub_zone() == "agent_inbox_detail" and self._selected_job_id:
            self.post_message(
                self.InboxJobActionRequested(self._selected_job_id, "expand")
            )

    @on(Button.Pressed, "#writing-agent-tab-chat")
    def _handle_tab_chat_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.set_panel_mode("chat", focus=True)

    @on(Button.Pressed, "#writing-agent-tab-inbox")
    def _handle_tab_inbox_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.set_panel_mode("inbox", focus=True)

    @on(Button.Pressed, "#writing-inbox-toggle-saved")
    def _handle_toggle_saved_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self._show_saved = not self._show_saved
        self._render_inbox_list()

    @on(OptionList.OptionSelected, "#writing-inbox-list")
    def _handle_inbox_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        job_id = str(event.option.id or "")
        if job_id:
            self.open_inbox_detail(job_id)

    @on(Button.Pressed, "#writing-inbox-action-primary")
    def _handle_inbox_primary_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if self._selected_job_id and self._detail_primary_action is not None:
            self.post_message(
                self.InboxJobActionRequested(
                    self._selected_job_id, self._detail_primary_action
                )
            )

    @on(Button.Pressed, "#writing-inbox-action-expand")
    def _handle_inbox_expand_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if self._selected_job_id:
            self.post_message(
                self.InboxJobActionRequested(self._selected_job_id, "expand")
            )

    @on(Button.Pressed, "#writing-inbox-action-secondary")
    def _handle_inbox_secondary_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if self._selected_job_id and self._detail_secondary_action is not None:
            self.post_message(
                self.InboxJobActionRequested(
                    self._selected_job_id, self._detail_secondary_action
                )
            )

    @on(Button.Pressed, "#writing-inbox-action-danger")
    def _handle_inbox_danger_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if self._selected_job_id and self._detail_danger_action is not None:
            self.post_message(
                self.InboxJobActionRequested(
                    self._selected_job_id, self._detail_danger_action
                )
            )

    @on(Input.Submitted, "#writing-agent-composer")
    def _handle_composer_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        if self._block_reason is not None or not self._project_available:
            return
        prompt = event.value.strip()
        if not prompt:
            return
        event.input.value = ""
        self._streaming = False
        self._stream_chunks.clear()
        self._stream_error = None
        from tldw_chatbook.UI.Writing_Modules.writing_assistant_controller import (
            WritingChatTurn,
        )

        self._turns.append(WritingChatTurn(role="user", content=prompt))
        self._render_transcript()
        self.post_message(self.PromptSubmitted(prompt))

    @on(Button.Pressed, "#writing-agent-copy")
    def _handle_copy_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if self._last_assistant_reply:
            self.post_message(self.CopyLastReplyRequested(self._last_assistant_reply))

    @on(Button.Pressed, "#writing-agent-clear")
    def _handle_clear_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.post_message(self.ClearRequested())

    @on(Button.Pressed, "#writing-agent-handoff")
    def _handle_handoff_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.post_message(self.OpenInConsoleRequested())

    @staticmethod
    def _find_last_assistant_reply(turns: Sequence[WritingChatTurn]) -> str:
        for turn in reversed(turns):
            if turn.role == "assistant" and turn.content:
                return turn.content
        return ""

    def _find_job(self, job_id: str) -> dict[str, Any] | None:
        for job in self._inbox_jobs:
            if str(job.get("id") or "") == job_id:
                return job
        return None

    def _contains_focus(self) -> bool:
        if not self.is_mounted:
            return False
        try:
            focused = self.app.focused
        except Exception:
            return False
        if focused is None:
            return False
        return focused is self or self in focused.ancestors

    def _focus_active_view(self) -> None:
        if not self.is_mounted:
            return
        if self._panel_mode == "chat":
            self.focus_composer()
            return
        if self._selected_job_id is not None:
            try:
                self.query_one("#writing-inbox-detail-scroll", VerticalScroll).focus()
                return
            except NoMatches:
                pass
        try:
            opt_list = self.query_one("#writing-inbox-list", OptionList)
            if opt_list.display and opt_list.option_count > 0:
                opt_list.focus()
                return
        except NoMatches:
            pass
        try:
            saved_btn = self.query_one("#writing-inbox-toggle-saved", Button)
            if saved_btn.display:
                saved_btn.focus()
                return
        except NoMatches:
            pass
        try:
            self.query_one("#writing-agent-tab-inbox", Button).focus()
        except NoMatches:
            self.focus()

    def _sync_panel_mode(self) -> None:
        is_chat = self._panel_mode == "chat"
        show_detail = (not is_chat) and (self._selected_job_id is not None)
        try:
            chat_tab = self.query_one("#writing-agent-tab-chat", Button)
            inbox_tab = self.query_one("#writing-agent-tab-inbox", Button)
            chat_tab.set_class(is_chat, "-writing-active")
            inbox_tab.set_class(not is_chat, "-writing-active")
        except NoMatches:
            pass
        try:
            self.query_one("#writing-agent-chat-view", Vertical).display = is_chat
            self.query_one("#writing-agent-inbox-view", Vertical).display = not is_chat
            self.query_one("#writing-inbox-list-view", Vertical).display = (
                not show_detail
            )
            self.query_one("#writing-inbox-detail-view", Vertical).display = show_detail
        except NoMatches:
            pass

    def _render_inbox_list(self) -> None:
        ready_count = 0
        active_jobs: list[dict[str, Any]] = []
        saved_jobs: list[dict[str, Any]] = []
        for job in self._inbox_jobs:
            status = str(job.get("status") or "").strip().lower()
            if status == "ready":
                ready_count += 1
            if status in _ACTIVE_INBOX_STATUSES:
                active_jobs.append(job)
            elif status == "saved":
                saved_jobs.append(job)

        try:
            inbox_tab = self.query_one("#writing-agent-tab-inbox", Button)
            inbox_tab.label = Text(
                f"Inbox ({ready_count})" if ready_count > 0 else "Inbox"
            )
            inbox_tab.set_class(ready_count > 0, "-writing-has-ready")
        except NoMatches:
            pass

        visible_jobs = list(active_jobs)
        if self._show_saved and saved_jobs:
            visible_jobs.extend(saved_jobs)

        try:
            opt_list = self.query_one("#writing-inbox-list", OptionList)
            empty_msg = self.query_one("#writing-inbox-empty", Static)
            saved_btn = self.query_one("#writing-inbox-toggle-saved", Button)
        except NoMatches:
            return

        prev_highlighted_id: str | None = None
        if opt_list.highlighted is not None and 0 <= opt_list.highlighted < opt_list.option_count:
            try:
                prev_highlighted_id = str(
                    opt_list.get_option_at_index(opt_list.highlighted).id or ""
                )
            except Exception:
                prev_highlighted_id = None

        opt_list.clear_options()
        for job in visible_jobs:
            job_id = str(job.get("id") or "")
            if not job_id:
                continue
            opt_list.add_option(Option(_format_inbox_row_label(job), id=job_id))

        if opt_list.option_count > 0:
            restored_idx = 0
            if prev_highlighted_id:
                for idx in range(opt_list.option_count):
                    if str(opt_list.get_option_at_index(idx).id or "") == prev_highlighted_id:
                        restored_idx = idx
                        break
            opt_list.highlighted = restored_idx
            opt_list.display = True
            empty_msg.display = False
        else:
            opt_list.display = False
            empty_msg.display = True
            if saved_jobs:
                empty_msg.update(
                    Text(
                        "No active helper jobs.\nExpand Saved below or use Ctrl+G h."
                    )
                )
            else:
                empty_msg.update(
                    Text("No helper jobs yet.\nUse Ctrl+G h to dispatch one.")
                )

        if saved_jobs:
            saved_btn.label = Text(f"Saved ({len(saved_jobs)})")
            saved_btn.set_class(self._show_saved, "-writing-active")
            saved_btn.display = True
        else:
            self._show_saved = False
            saved_btn.display = False

    def _render_inbox_detail(self, *, reset_scroll: bool = False) -> None:
        job = (
            self._find_job(self._selected_job_id)
            if self._selected_job_id is not None
            else None
        )
        if job is None:
            self._detail_primary_action = None
            self._detail_secondary_action = None
            self._detail_danger_action = None
            return

        job_id = str(job.get("id") or "")
        kind = str(job.get("kind") or "custom").strip().lower()
        status = str(job.get("status") or "queued").strip().lower()
        kind_label = HELPER_KIND_LABELS.get(kind, kind.replace("_", " ").title())
        title = str(job.get("title") or job.get("prompt") or "Helper Job").strip()
        has_scene = bool(str(job.get("origin_scene_id") or "").strip())
        target_label = self._target_labels.get(job_id) or (
            "Scene" if has_scene else "Project"
        )
        dup_warning = self._duplicate_warnings.get(job_id)
        save_disabled = (self._save_disabled_reasons.get(job_id) or "").strip() or None

        try:
            self.query_one("#writing-inbox-detail-header", Static).update(
                Text(f"[{kind_label}] {title}")
            )
            self.query_one("#writing-inbox-detail-target", Static).update(
                Text(f"{status.title()} · {target_label}")
            )
            notice = self.query_one("#writing-inbox-detail-notice", Static)
            if save_disabled and status == "ready" and kind in {
                "character",
                "world_info",
                "research",
            }:
                notice.update(Text(save_disabled))
                notice.display = True
            else:
                notice.update(Text(""))
                notice.display = False

            preview = format_helper_preview_markdown(
                job, duplicate_name_warning=dup_warning
            )
            self.query_one("#writing-inbox-detail-body", Static).update(Text(preview))
            if reset_scroll:
                self.query_one(
                    "#writing-inbox-detail-scroll", VerticalScroll
                ).scroll_home(animate=False)
        except NoMatches:
            pass

        try:
            primary_btn = self.query_one("#writing-inbox-action-primary", Button)
            expand_btn = self.query_one("#writing-inbox-action-expand", Button)
            secondary_btn = self.query_one("#writing-inbox-action-secondary", Button)
            danger_btn = self.query_one("#writing-inbox-action-danger", Button)
            secondary_row = self.query_one(
                "#writing-inbox-actions-secondary", Horizontal
            )
        except NoMatches:
            return

        for btn in (primary_btn, expand_btn, secondary_btn, danger_btn):
            btn.remove_class("-active")

        self._detail_primary_action = None
        self._detail_secondary_action = None
        self._detail_danger_action = None

        if status == "ready":
            if kind in {"character", "world_info"}:
                primary_btn.label = "Save & Link" if has_scene else "Save"
                primary_btn.disabled = bool(save_disabled)
                self._detail_primary_action = "save"
                secondary_btn.label = "Copy"
                secondary_btn.display = True
                self._detail_secondary_action = "copy"
            elif kind == "research":
                primary_btn.label = "Save Citations"
                primary_btn.disabled = bool(save_disabled)
                self._detail_primary_action = "save"
                secondary_btn.label = "Copy Brief"
                secondary_btn.display = True
                self._detail_secondary_action = "copy"
            else:
                primary_btn.label = "Mark Done"
                primary_btn.disabled = False
                self._detail_primary_action = "mark_done"
                secondary_btn.label = "Copy"
                secondary_btn.display = True
                self._detail_secondary_action = "copy"
            danger_btn.label = "Discard"
            danger_btn.display = True
            self._detail_danger_action = "discard"
            secondary_row.display = True
        elif status in {"queued", "running"}:
            primary_btn.label = "Cancel"
            primary_btn.disabled = False
            self._detail_primary_action = "cancel"
            secondary_btn.display = False
            danger_btn.display = False
            secondary_row.display = False
        elif status in {"failed", "interrupted", "cancelled"}:
            primary_btn.label = "Retry"
            primary_btn.disabled = False
            self._detail_primary_action = "retry"
            secondary_btn.display = False
            danger_btn.label = "Discard"
            danger_btn.display = True
            self._detail_danger_action = "discard"
            secondary_row.display = True
        else:  # saved
            primary_btn.label = "Saved ✓"
            primary_btn.disabled = True
            self._detail_primary_action = None
            secondary_btn.label = "Copy Brief" if kind == "research" else "Copy"
            secondary_btn.display = True
            self._detail_secondary_action = "copy"
            danger_btn.label = "Delete"
            danger_btn.display = True
            self._detail_danger_action = "delete"
            secondary_row.display = True

    def _sync_provider_widgets(self) -> None:
        try:
            self.query_one("#writing-agent-provider", Static).update(
                Text(self._provider_label)
            )
        except NoMatches:
            pass
        try:
            notice = self.query_one("#writing-agent-notice", Static)
            if self._block_reason:
                notice.update(Text(self._block_reason))
                notice.display = True
            else:
                notice.update(Text(""))
                notice.display = False
        except NoMatches:
            pass
        try:
            composer = self.query_one("#writing-agent-composer", Input)
            composer.disabled = (self._block_reason is not None) or (
                not self._project_available
            )
        except NoMatches:
            pass

    def _sync_copy_button(self) -> None:
        try:
            copy_btn = self.query_one("#writing-agent-copy", Button)
            copy_btn.disabled = not bool(self._last_assistant_reply)
        except NoMatches:
            pass

    def _render_transcript(self) -> None:
        doc = Text()
        if not self._turns and not self._streaming and not self._stream_error:
            doc.append(
                "Ask for feedback, tighten a selected passage, or hand off to Console.",
                style="dim",
            )
        else:
            for idx, turn in enumerate(self._turns):
                if idx:
                    doc.append("\n\n")
                speaker = "You" if turn.role == "user" else "Assistant"
                doc.append(f"{speaker}\n", style="bold")
                doc.append(turn.content)

            if self._streaming:
                if len(doc):
                    doc.append("\n\n")
                doc.append("Assistant\n", style="bold")
                live_text = "".join(self._stream_chunks)
                if live_text:
                    doc.append(live_text)
                else:
                    doc.append("…", style="dim")

            if self._stream_error:
                if len(doc):
                    doc.append("\n\n")
                doc.append("Error: ", style="bold")
                doc.append(self._stream_error)

        try:
            body = self.query_one("#writing-agent-transcript-body", Static)
            body.update(doc)
        except NoMatches:
            return
        try:
            scroller = self.query_one("#writing-agent-transcript", VerticalScroll)
            scroller.scroll_end(animate=False)
        except NoMatches:
            pass


__all__ = ["WritingAgentPanel"]
