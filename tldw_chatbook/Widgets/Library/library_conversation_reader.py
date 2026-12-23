"""Permanent read-only work pane for saved Library conversations."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

from rich.cells import cell_len
from textual import events, on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches, QueryError
from textual.message import Message
from textual.widgets import Button, Input, Static

from tldw_chatbook.Library.library_conversation_reader_state import (
    CONVERSATION_OUTSIDE_RESULTS_LABEL,
    CONVERSATION_OUTSIDE_RESULTS_SENTENCE,
    ConversationMessageView,
    ConversationReaderState,
)
from tldw_chatbook.Library.library_shell_state import library_disabled_action_label
from tldw_chatbook.Utils.input_validation import escape_markup
from tldw_chatbook.Widgets.Library.library_adaptive_reader_shell import (
    AdaptiveReaderShellResized,
)
from tldw_chatbook.Workspaces.conversation_browser_state import (
    format_console_relative_age,
)

#: TASK-34000.35 (L-31, owner O3): the one line under the action row when
#: "Use as source" links the conversation on press. It no longer says
#: "Pressing this": it sits under a row of actions, not under one button.
LIBRARY_CONVERSATION_LINK_ON_USE_REASON = (
    "Adds it to this workspace first — you can undo."
)

#: Textual's ``Button.get_content_width`` adds one cell each side of its
#: label; the row's CSS padding (the button's gutter) is added on top.
_ACTION_BUTTON_CHROME = 2


def conversation_action_columns(widths: Sequence[int], available: int) -> int:
    """Return how many columns the reader's action row can paint whole.

    TASK-34000.35 (R10): Textual has no wrapping layout, so the reader
    measures its displayed actions and picks one row, two columns, or one
    action per row -- the first that clips no label.

    Args:
        widths: Each displayed action's painted width, in reading order.
        available: The cells the row has; ``<= 0`` before the first layout.

    Returns:
        ``len(widths)`` (one row) when they fit or nothing is measured yet,
        ``2`` when two columns fit, else ``1``.
    """
    if available <= 0 or len(widths) <= 1:
        return max(1, len(widths))
    if sum(widths) <= available:
        return len(widths)
    if max(widths[0::2]) + max(widths[1::2]) <= available:
        return 2
    return 1


def _open_console_disabled_tooltip(state: ConversationReaderState) -> str | None:
    """Describe the current reason the retained transcript cannot be opened."""
    if state.outside_results and state.loaded_id:
        return CONVERSATION_OUTSIDE_RESULTS_SENTENCE
    if state.loaded_actions_eligible:
        return None
    if state.bulk_active:
        return "Finish bulk selection before opening a conversation in Console."
    if state.loading:
        return "Wait for the selected conversation to finish loading."
    if state.unavailable:
        return "The selected conversation is unavailable."
    if state.error:
        return "Try again before opening the selected conversation in Console."
    if (
        state.selected_id != state.loaded_id
        or state.selected_version != state.loaded_version
        or state.generation != state.loaded_generation
    ):
        return "The selected conversation does not match the retained transcript."
    return "Wait for the complete selected transcript before opening it in Console."


def _outside_results_tooltip(state: ConversationReaderState) -> str | None:
    """Why a fenced Archive/Restore or Undo is off (TASK-34000.35 C3)."""
    if state.outside_results and state.loaded_id:
        return CONVERSATION_OUTSIDE_RESULTS_SENTENCE
    return None


def library_conversation_link_would_unblock(
    state: ConversationReaderState,
    loaded_metadata: Mapping[str, Any],
) -> bool:
    """Return whether a workspace link is what would unblock this hand-off.

    (task-32107) The ONE rule behind both the reader's link affordance and
    the screen handler's decision to link before staging: the button's
    enabled state and the press's behaviour cannot disagree because they ask
    the same question of the same three inputs.

    Fenced by ``loaded_actions_in_results`` (review round 2 of task-32056): the
    link writes membership for the RETAINED ``loaded_id``, so while a newly
    selected conversation is still loading, the visible-but-stale transcript
    would otherwise be the one linked.

    Args:
        state: The reader state, whose load fence answers first.
        loaded_metadata: The controller-injected metadata carrying
            ``_workspace_block`` and ``_workspace_block_linkable``.

    Returns:
        True when a link into the active workspace resolves the only block.
    """
    return (
        state.loaded_actions_in_results
        and bool(str(loaded_metadata.get("_workspace_block") or "").strip())
        and bool(loaded_metadata.get("_workspace_block_linkable"))
    )


def library_conversation_block_sentence(
    state: ConversationReaderState,
    *,
    blocked: str,
    detail: str = "",
    link_offered: bool = False,
) -> str | None:
    """Return the one sentence that explains a refused Console hand-off.

    (task-32101) The single source for all three surfaces that state the
    refusal: the disabled action's tooltip, the reason line beneath it, and
    the ``c`` accelerator's toast. They used to be three separate strings,
    which is how the line under the button ended up repeating the action
    name the button already carried and the key ended up saying nothing at
    all.

    Args:
        state: The reader state, whose load fence answers first -- while it
            holds, the workspace block is not the reason the press is
            unavailable.
        blocked: The short workspace refusal phrase ("not in this
            workspace"), or empty when the conversation is eligible.
        detail: The eligibility rule's own recovery sentence, used for the
            blocks a link cannot resolve.
        link_offered: Whether Use as source links the conversation on
            press; the link is only PROMISED when it is.

    Returns:
        The sentence, or ``None`` when the hand-off may run.
    """
    load_block = _open_console_disabled_tooltip(state)
    if load_block:
        return load_block
    if not blocked:
        return None
    if link_offered:
        # task-32107: a block a link can resolve no longer refuses -- the
        # press links and proceeds -- and membership decides what a Console
        # turn may read, so the widening is stated before it happens, in one
        # line (TASK-34000.35 O3). The action's NAME stays on the action
        # (task-32101 AC#4); this line explains it, it does not re-label it.
        return LIBRARY_CONVERSATION_LINK_ON_USE_REASON
    return detail or f"This conversation is {blocked}."


class LibraryConversationReader(Vertical):
    """Render one retained Conversations Read/Info pane from pure state."""

    class MessagesSynced(Message):
        """Notify the controller that current transcript rows are mounted."""

        def __init__(self, reader_generation: int, find_query: str) -> None:
            self.reader_generation = reader_generation
            self.find_query = find_query
            super().__init__()

    def __init__(
        self,
        state: ConversationReaderState,
        *,
        metadata: Mapping[str, Any] | None = None,
        loaded_metadata: Mapping[str, Any] | None = None,
        selected_metadata: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.state = state
        self.loaded_metadata = dict(loaded_metadata or metadata or {})
        self.selected_metadata = dict(selected_metadata or {})
        self._action_row_widths: tuple[int, ...] = ()
        self._message_sync_generation = 0
        self._find_navigation_key = None
        self._find_navigation_index = -1
        self._pending_find_navigation_index: int | None = None
        self._find_open = bool(state.find_query)

    def _workspace_block(self) -> str:
        """Return the short workspace refusal reason, or empty when eligible.

        Injected by the controller alongside the other computed metadata
        keys (``_list_status``/``_list_summary``): the reason is derived
        from the workspace registry, which this pure widget never reads.
        """
        return str(self.loaded_metadata.get("_workspace_block") or "").strip()

    def _workspace_block_detail(self) -> str:
        """Return the eligibility rule's own sentence for this block, if any."""
        return str(self.loaded_metadata.get("_workspace_block_detail") or "").strip()

    def _workspace_link_offered(self) -> bool:
        """Whether a workspace link would actually resolve the block."""
        return library_conversation_link_would_unblock(self.state, self.loaded_metadata)

    def _actions_enabled(self) -> bool:
        """Whether the Console hand-off may run with nothing else happening."""
        return self.state.loaded_actions_in_results and not self._workspace_block()

    def _source_press_enabled(self) -> bool:
        """Whether "Use as source" may be pressed at all.

        (task-32107, user decision) A block a LINK can resolve no longer
        disables the hand-off -- pressing it links the conversation into the
        active workspace and proceeds, in one undoable step. The load fence
        and the blocks a link cannot resolve still disable it.
        """
        return self._actions_enabled() or self._workspace_link_offered()

    def _workspace_link_receipt(self) -> str:
        """Return the workspace the last press linked into, or empty.

        (re-review P3) Withheld while ANY workspace block stands, because the
        receipt's whole claim is "this conversation can now be used in
        Console". Activating a workspace this conversation is not in brings
        the block straight back, and the reader would otherwise paint the
        refusal sentence and a receipt contradicting it, one under the other.
        The block is recomputed on every sync, so this needs no state of its
        own -- and the receipt reappears untouched if that workspace is made
        active again.
        """
        if self._workspace_block():
            return ""
        return str(self.loaded_metadata.get("_workspace_link_receipt") or "").strip()

    def _link_receipt_line_shown(self) -> bool:
        """Whether the "✓ linked" line paints under the action row.

        TASK-34000.35 final review M3: its claim ("can now be used in
        Console") is withheld while the loaded conversation is "Not in
        current results", as it is while a workspace block stands; Undo stays
        in the row, disabled with its reason (C3). The line returns untouched
        when the filter clears, because its data stays in the metadata.
        """
        return bool(self._workspace_link_receipt()) and not (
            self.state.outside_results and self.state.loaded_id
        )

    def _source_label(self) -> str:
        """Return the hand-off button label, marked when it is refused.

        (task-32101) The non-colour disabled marker belongs on the control
        that carries the action name, so the reason line beneath it need not
        repeat that name to carry the marker. It follows the button's real
        ``disabled`` state (task-32107): a pressable action never wears the
        "○" the glyph legend reserves for a blocked one.
        """
        return library_disabled_action_label(
            "Use as source", not self._source_press_enabled()
        )

    def _blocked_reason_line(self) -> str:
        """Return the wrapping reason line shown under a blocked action.

        (fix round 1) The reason used to live in the ``Button`` label,
        which Textual renders on a single truncating line -- at 100x30 the
        Conversations reader pane is ~43 cells and it clipped to "...not in
        this worksp". A ``Static`` wraps, so the copy survives every width.

        (task-32101) It is the refusal SENTENCE, not a second copy of the
        action name: repeating "○ Open in Console" under the button that
        already says it read as two controls. The disabled marker moved onto
        the button label, where the one action name lives.
        """
        if not self._workspace_block():
            return ""
        return self._open_console_tooltip() or ""

    def _open_console_tooltip(self) -> str | None:
        """Return the current reason the hand-off cannot run.

        (review round 2) The load fence answers first -- while it holds, the
        workspace block is not the reason the press is unavailable -- and the
        remedy is only NAMED when it is actually on screen. A block linking
        cannot resolve keeps the eligibility rule's own recovery sentence
        ("Select an active workspace...") instead of pointing at a hidden
        button. (task-32101) The rule itself lives in
        ``library_conversation_block_sentence``, shared with the screen's
        ``c`` accelerator so the key cannot say something else.
        """
        return library_conversation_block_sentence(
            self.state,
            blocked=self._workspace_block(),
            detail=self._workspace_block_detail(),
            link_offered=self._workspace_link_offered(),
        )

    def compose(self) -> ComposeResult:
        """Compose stable controls and the initially available transcript."""
        with Horizontal(classes="ds-toolbar library-conversation-reader-modes"):
            is_read = self.state.mode == "read"
            is_info = self.state.mode == "info"
            read = Button(
                "✓ Read" if is_read else "Read",
                id="library-conversation-reader-read",
                classes="library-canvas-action",
                compact=True,
            )
            read.set_class(is_read, "-selected")
            read.set_class(is_read, "is-active")
            yield read
            info = Button(
                "✓ Info" if is_info else "Info",
                id="library-conversation-reader-info",
                classes="library-canvas-action",
                compact=True,
            )
            info.set_class(is_info, "-selected")
            info.set_class(is_info, "is-active")
            yield info
            find_open = self._find_open or bool(self.state.find_query)
            find_toggle = Button(
                "✓ Find" if find_open else "Find",
                id="library-conversation-reader-find-toggle",
                classes="library-canvas-action",
                compact=True,
                tooltip="Find in transcript (Ctrl+F)",
            )
            find_toggle.display = is_read
            find_toggle.set_class(find_open, "is-active")
            yield find_toggle
        # (task-32056) The hand-off is header chrome, beside Read/Info,
        # where Media puts "Use in Console" -- it used to sit at the very
        # bottom of the pane, below a 30-message transcript. Stacked, not
        # a row, until TASK-34000.35 (L-31): one row that wraps to two
        # columns, then one per row, only when its labels do not fit
        # (``conversation_action_columns``); the reason and the receipt sit
        # directly under it.
        receipt_workspace = self._workspace_link_receipt()
        with Horizontal(classes="ds-toolbar library-conversation-reader-actions"):
            open_console = Button(
                "Restore and resume"
                if (
                    self.loaded_metadata.get("archived")
                    or self.loaded_metadata.get("workspace_archived")
                )
                else "Resume conversation",
                id="library-conversation-open-console",
                classes="library-canvas-action",
                compact=True,
            )
            open_console.disabled = not self.state.loaded_actions_in_results
            open_console.tooltip = _open_console_disabled_tooltip(self.state)
            yield open_console
            for action, label in (
                ("archive", "Archive conversation"),
                ("restore", "Restore only"),
            ):
                button = Button(
                    label,
                    id=f"library-conversation-{action}",
                    classes="library-canvas-action",
                    compact=True,
                )
                button.display = bool(self.loaded_metadata.get("archived")) == (
                    action == "restore"
                )
                button.disabled = not self.state.loaded_actions_in_results
                button.tooltip = _outside_results_tooltip(self.state)
                yield button
            # (task-32107) The inverse of the membership "Use as source"
            # just wrote: membership decides what a Console turn may read, so
            # the widening is a visible, reversible act, not a side effect.
            undo = Button(
                "Undo link",
                id="library-conversation-link-undo",
                classes="library-canvas-action",
                compact=True,
            )
            undo.display = bool(receipt_workspace)
            undo.disabled = not self.state.loaded_actions_in_results
            undo.tooltip = _outside_results_tooltip(self.state)
            yield undo
            retry = Button(
                "Retry",
                id="library-conversation-reader-retry",
                classes="library-canvas-action",
                compact=True,
            )
            retry.display = bool(self.state.error or self.state.unavailable)
            yield retry
            # TASK-34000.35 (review Minor 1): the reason below explains this
            # action, so it is the LAST one: a wrapped row puts it on the
            # line directly above the reason (task-32107's adjacency rule).
            source = Button(
                self._source_label(),
                id="library-conversation-use-source",
                classes="library-canvas-action",
                compact=True,
            )
            source.disabled = not self._source_press_enabled()
            source.tooltip = self._open_console_tooltip()
            yield source
        # (task-32107 review, fix round 1) The reason sits directly under the
        # row it explains (TASK-34000.35 R11). ``sync_state`` patches by id.
        blocked_reason = Static(
            self._blocked_reason_line(),
            id="library-conversation-open-console-blocked",
            classes="library-conversation-reader-block-reason",
            markup=False,
        )
        # (fix round 1) Visibility and content come from ONE predicate:
        # the line answers the load fence first, so gating display on
        # the workspace block alone showed "Wait for the selected
        # conversation to finish loading." under a button that was on
        # screen for a different reason.
        blocked_reason.display = bool(self._blocked_reason_line())
        yield blocked_reason
        # (task-32107) The receipt for the membership "Use as source" just
        # wrote; its Undo is in the action row above.
        receipt = Static(
            f"✓ linked · {receipt_workspace} · this conversation can now "
            "be used in Console",
            id="library-conversation-link-receipt",
            classes="library-conversation-reader-block-reason",
            markup=False,
        )
        receipt.display = self._link_receipt_line_shown()
        yield receipt
        yield Static(
            self._status_text(),
            id="library-conversation-reader-status",
            markup=False,
        )
        find_visible = self.state.mode == "read" and (
            self._find_open or bool(self.state.find_query)
        )
        find = Input(
            value=self.state.find_query,
            placeholder="Find in complete transcript…",
            id="library-conversation-reader-find",
        )
        find.display = find_visible
        yield find
        find_nav = Horizontal(
            classes="ds-toolbar", id="library-conversation-find-navigation"
        )
        find_nav.display = find_visible
        with find_nav:
            for direction, label in (
                ("previous", "Find previous"),
                ("next", "Find next"),
            ):
                yield Button(
                    label,
                    id=f"library-conversation-find-{direction}",
                    compact=True,
                    disabled=not self.state.find_matches,
                )
        find_pos = Static("", id="library-conversation-find-position", markup=False)
        find_pos.display = find_visible
        yield find_pos
        messages = VerticalScroll(id="library-conversation-reader-messages")
        messages.display = self.state.mode == "read"
        with messages:
            for message in self.state.messages:
                yield self._message_widget(message)
        info_body = Static(
            self._metadata_text(),
            id="library-conversation-reader-info-body",
            markup=False,
        )
        info_body.display = self.state.mode == "info"
        yield info_body

    def on_mount(self) -> None:
        """Project initial labels and visibility without replacing this widget."""
        self.sync_state(
            self.state,
            loaded_metadata=self.loaded_metadata,
            selected_metadata=self.selected_metadata,
        )

    def on_resize(self) -> None:
        """Keep the current reader control visible after viewport geometry settles."""
        self._sync_action_row_fit()
        focused = self.screen.focused
        if focused is not None and self in focused.ancestors:
            self.call_after_refresh(self._reveal_reader_focus, focused)

    def _reveal_reader_focus(self, focused) -> None:
        """Do not let delayed resize work replace a newer focus choice."""
        if (
            self.is_mounted
            and self.screen.focused is focused
            and self in focused.ancestors
            and not getattr(focused, "_pruning", False)
        ):
            # Reveal the viewport first: Textual's nested-row reveal can
            # scroll the transcript while leaving that viewport below the fold.
            parent = focused.parent
            if (
                parent is not None
                and parent.id == "library-conversation-reader-messages"
            ):
                parent.scroll_visible(animate=False, immediate=True)
            focused.scroll_visible(animate=False, immediate=True)

    def on_show(self) -> None:
        """Re-fit the action row when the reader returns to the screen."""
        self._sync_action_row_fit()

    def _sync_action_row_fit(self) -> None:
        """Wrap the action row only when one row would clip a label (R10).

        Measures each displayed action's painted width (its label, Button's
        own two cells, and its CSS padding) against the cells the row really
        has: the reader's content width less a vertical scrollbar and the
        row's padding. A label change alone never relayouts an auto-width
        Button, and the row's arrangement is cached by its own size, so a
        changed width set relayouts the buttons (which clears the row's
        cache). The modifier classes are library-prefixed so their rules
        stay out of the boot bundle (TASK-34000.35 PF2).
        """
        if self.content_size.width == 0:
            return
        try:
            row = self.query_one(".library-conversation-reader-actions")
        except (NoMatches, QueryError):
            return
        buttons = [
            child
            for child in row.children
            if isinstance(child, Button) and child.display
        ]
        widths = tuple(
            cell_len(str(button.label))
            + _ACTION_BUTTON_CHROME
            + button.styles.gutter.width
            for button in buttons
        )
        available = self.scrollable_content_region.width - row.styles.gutter.width
        columns = conversation_action_columns(widths, available)
        row.set_class(
            columns == 2 and len(widths) > 2, "library-conversation-actions-two-col"
        )
        row.set_class(
            columns == 1 and len(widths) > 1, "library-conversation-actions-stacked"
        )
        if widths != self._action_row_widths:
            self._action_row_widths = widths
            for button in buttons:
                button.refresh(layout=True)

    @staticmethod
    def _message_copy(message: ConversationMessageView) -> str:
        # task-32067: the same compact age the Conversations list shows
        # ("27m", "2d"), not the stored ISO stamp the transcript used to
        # repeat above every message. Unparseable stamps format to "", and
        # the join below then drops the slot entirely.
        age = format_console_relative_age(
            message.timestamp, now=datetime.now(timezone.utc)
        )
        heading = " · ".join(value for value in (message.sender, age) if value)
        return f"{heading}\n{message.text}" if heading else message.text

    @classmethod
    def _message_widget(cls, message: ConversationMessageView) -> Static:
        row = Static(
            cls._message_copy(message),
            classes="library-conversation-reader-message",
            markup=False,
        )
        row.message_id = message.message_id
        row.can_focus = True
        return row

    def _metadata_text(self) -> str:
        loaded = self.state.loaded_id is not None
        title = str(self.loaded_metadata.get("title") or "Unknown title")
        conversation_id = self.state.loaded_id or "unknown"
        version = self.state.loaded_version
        workspace = str(
            self.loaded_metadata.get("workspace")
            or self.loaded_metadata.get("workspace_name")
            or "unassigned"
        )
        updated = str(
            self.loaded_metadata.get("last_modified")
            or self.loaded_metadata.get("updated_at")
            or self.loaded_metadata.get("updated")
            or "unknown"
        )
        raw_keywords = self.loaded_metadata.get("keywords")
        if isinstance(raw_keywords, (list, tuple)):
            keywords = ", ".join(str(value) for value in raw_keywords if str(value))
        else:
            keywords = ""
        return "\n".join(
            (
                f"Title: {title}",
                f"Conversation ID: {conversation_id}",
                f"Version: {version if version is not None else 'unknown'}",
                f"Messages: {self.state.message_total if loaded else 'unknown'}",
                f"Workspace: {workspace}",
                f"Updated: {updated}",
                f"Keywords: {keywords or 'unknown'}",
                "Authority: local saved conversation",
            )
        )

    def _status_text(self) -> str:
        """Compose the one-line status, what changes first.

        TASK-34000.35 (L-31 review I1): the line is cut with an ellipsis that
        keeps its head, so it leads with "Not in current results", then any
        error copy, then live Find feedback, then the reader's own state;
        the collapsed list's summary goes last. The tooltip has it all.
        """
        state = self.state
        list_status = str(self.loaded_metadata.get("_list_status") or "").strip()
        if list_status:
            return list_status
        list_summary = str(self.loaded_metadata.get("_list_summary") or "").strip()

        selected_title = str(
            self.selected_metadata.get("title")
            or state.selected_id
            or "selected conversation"
        )
        loaded_title = str(
            self.loaded_metadata.get("title")
            or state.loaded_id
            or "loaded conversation"
        )

        find_copy = ""
        if state.find_query:
            find_copy = (
                f"Find: {len(state.find_matches)} exact "
                f"{'match' if len(state.find_matches) == 1 else 'matches'}."
                if state.find_complete
                else "Searching complete transcript…"
            )

        def with_list_summary(copy: str, *, error: bool = False) -> str:
            lead = (copy, find_copy) if error else (find_copy, copy)
            return " · ".join(part for part in (*lead, list_summary) if part)

        if state.bulk_active:
            if state.bulk_loaded_preview_selected is True:
                preview = "The retained transcript is included and remains read-only."
            elif state.bulk_loaded_preview_selected is False:
                preview = (
                    "The retained transcript is not included and remains read-only."
                )
            else:
                preview = "No transcript is retained; Read and Info remain available."
            return with_list_summary(
                f"Bulk selection: {state.bulk_selected_count} conversations. {preview}"
            )
        if state.unavailable:
            copy = state.error or "Conversation unavailable."
            if state.selected_id:
                copy = f"{copy} Selected {selected_title} ({state.selected_id})."
            if state.loaded_id and state.loaded_id != state.selected_id:
                copy += f" Showing {loaded_title} ({state.loaded_id})."
            return with_list_summary(copy, error=True)
        if state.error:
            if state.loaded_id:
                copy = state.error
                if state.selected_id:
                    copy += f" Selected {selected_title} ({state.selected_id})."
                copy += f" Showing {loaded_title} ({state.loaded_id})."
                return with_list_summary(copy, error=True)
            selected = state.selected_id
            if selected:
                copy = f"{state.error} Selected {selected_title} ({selected})."
                if state.loaded_id and state.loaded_id != selected:
                    copy += f" Showing {loaded_title} ({state.loaded_id})."
                return with_list_summary(copy, error=True)
            return with_list_summary(state.error, error=True)
        if state.loading:
            selected = state.selected_id or "selected conversation"
            if state.loaded_id and state.loaded_id != selected:
                return with_list_summary(
                    f"Loading {selected_title} ({selected}); showing "
                    f"{loaded_title} ({state.loaded_id}) until ready."
                )
            return with_list_summary(f"Loading {selected_title} ({selected})…")
        if state.loaded_id:
            suffix = "complete" if state.complete else "loading more"
            # task-32067: by TITLE. This line is the reader's only identity
            # cue and it read "Loaded bf20fab2-0474-…" -- a raw UUID, which
            # names nothing the user has ever seen. Untitled conversations
            # get the neutral phrase, never the id.
            name = str(self.loaded_metadata.get("title") or "").strip() or (
                "this conversation"
            )
            msg_word = "message" if state.message_total == 1 else "messages"
            loaded = with_list_summary(
                f"Loaded {name} · {len(state.messages)} of "
                f"{state.message_total} {msg_word} · {suffix}."
            )
            if state.outside_results:
                return f"{CONVERSATION_OUTSIDE_RESULTS_LABEL} · {loaded}"
            return loaded
        return with_list_summary("Select a conversation to read it here.")

    def sync_state(
        self,
        state: ConversationReaderState,
        *,
        metadata: Mapping[str, Any] | None = None,
        loaded_metadata: Mapping[str, Any] | None = None,
        selected_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        """Patch state, labels, and progressive message rows in place."""
        # task-32361 (critique #10, B D11): the adaptive layout asks
        # ``reader_has_item`` -- ``selected_id is not None`` -- but it is only
        # resolved from ``AdaptiveReaderShellResized``, and the Conversations
        # selection settles one refresh AFTER the shell mounts. Measured at
        # 235x52 with a conversation open: list 137, Reader 44, because the
        # empty-Reader rule (task-31979) had already given the list the
        # Reader's columns and nothing re-asked. Announce the flip from the
        # one place every selection change reaches this pane; the screen's
        # existing ``@on(AdaptiveReaderShellResized)`` re-resolves.
        had_item = self.state.selected_id is not None
        self.state = state
        if self.is_mounted and (state.selected_id is not None) != had_item:
            self.post_message(AdaptiveReaderShellResized())
        if loaded_metadata is not None or metadata is not None:
            self.loaded_metadata = dict(loaded_metadata or metadata or {})
        if selected_metadata is not None:
            self.selected_metadata = dict(selected_metadata)
        if not self.is_mounted:
            return

        try:
            read = self.query_one("#library-conversation-reader-read", Button)
            info = self.query_one("#library-conversation-reader-info", Button)
            status = self.query_one("#library-conversation-reader-status", Static)
            find = self.query_one("#library-conversation-reader-find", Input)
            messages = self.query_one(
                "#library-conversation-reader-messages", VerticalScroll
            )
            info_body = self.query_one("#library-conversation-reader-info-body", Static)
            open_console = self.query_one("#library-conversation-open-console", Button)
            blocked_reason = self.query_one(
                "#library-conversation-open-console-blocked", Static
            )
            receipt = self.query_one("#library-conversation-link-receipt", Static)
            undo = self.query_one("#library-conversation-link-undo", Button)
            retry = self.query_one("#library-conversation-reader-retry", Button)
            find_position = self.query_one(
                "#library-conversation-find-position", Static
            )
            find_navigation = self.query_one("#library-conversation-find-navigation")
            find_buttons = tuple(
                self.query_one(f"#library-conversation-find-{direction}", Button)
                for direction in ("previous", "next")
            )
            source = self.query_one("#library-conversation-use-source", Button)
            archive_buttons = {
                action: self.query_one(f"#library-conversation-{action}", Button)
                for action in ("archive", "restore")
            }
        except (NoMatches, QueryError):
            # A retained-reader recompose can briefly leave the mounted
            # parent with an incomplete child tree. State and metadata were
            # assigned above, so the replacement compose will render this
            # arrival without a worker exception.
            return
        is_read = state.mode == "read"
        is_info = state.mode == "info"
        read.label = "✓ Read" if is_read else "Read"
        info.label = "✓ Info" if is_info else "Info"
        read.set_class(is_read, "-selected")
        read.set_class(is_read, "is-active")
        info.set_class(is_info, "-selected")
        info.set_class(is_info, "is-active")
        status.update(self._status_text())
        if find.value != state.find_query and not find.has_focus:
            find.value = state.find_query
        if state.find_query:
            self._find_open = True
        find_visible = state.mode == "read" and (
            self._find_open or bool(state.find_query)
        )
        find.display = find_visible
        try:
            find_toggle = self.query_one(
                "#library-conversation-reader-find-toggle", Button
            )
        except (NoMatches, QueryError):
            find_toggle = None
        if find_toggle is not None:
            find_toggle.display = is_read
            find_toggle.label = "✓ Find" if find_visible else "Find"
            find_toggle.set_class(find_visible, "is-active")
        find_key = (state.loaded_id, state.loaded_generation, state.find_query)
        if find_key != self._find_navigation_key:
            self._find_navigation_key = find_key
            self._find_navigation_index = -1
            self._pending_find_navigation_index = None
            find_position.update("")
        find_navigation.display = find_visible
        find_position.display = find_visible
        for button in find_buttons:
            button.disabled = not (
                state.loaded_actions_eligible
                and state.find_complete
                and state.find_matches
            )
        messages.display = state.mode == "read"
        info_body.update(self._metadata_text())
        info_body.display = state.mode == "info"

        open_console.label = (
            "Restore and resume"
            if (
                self.loaded_metadata.get("archived")
                or self.loaded_metadata.get("workspace_archived")
            )
            else "Resume conversation"
        )
        open_console.disabled = not state.loaded_actions_in_results
        open_console.tooltip = _open_console_disabled_tooltip(state)
        source.label = self._source_label()
        source.disabled = not self._source_press_enabled()
        source.tooltip = self._open_console_tooltip()
        for action, button in archive_buttons.items():
            button.display = bool(self.loaded_metadata.get("archived")) == (
                action == "restore"
            )
            button.disabled = not state.loaded_actions_in_results
            button.tooltip = _outside_results_tooltip(state)
        blocked_reason.update(self._blocked_reason_line())
        blocked_reason.display = bool(self._blocked_reason_line())
        receipt_workspace = self._workspace_link_receipt()
        receipt.update(
            f"✓ linked · {receipt_workspace} · this conversation can now "
            "be used in Console"
        )
        receipt.display = self._link_receipt_line_shown()
        undo.display = bool(receipt_workspace)
        retry.display = bool(state.error or state.unavailable)
        undo.disabled = not state.loaded_actions_in_results
        undo.tooltip = _outside_results_tooltip(state)
        # TASK-34000.35 (R13): the status is one line with an ellipsis; its
        # tooltip carries the whole text, escaped (a title can be "[b]...").
        status.tooltip = escape_markup(self._status_text())
        self._sync_action_row_fit()

        self._message_sync_generation += 1
        self.call_later(self._sync_messages, self._message_sync_generation)

    @on(Button.Pressed, "#library-conversation-reader-find-toggle")
    def handle_find_toggle_pressed(self, event: Button.Pressed) -> None:
        """Toggle the collapsible transcript Find bar (LIB-08)."""
        event.stop()
        self.toggle_find_bar()

    def toggle_find_bar(self, open_bar: bool | None = None) -> bool:
        """Open or close the transcript Find bar and move focus appropriately."""
        if self.state.mode != "read":
            return False
        next_open = (not self._find_open) if open_bar is None else bool(open_bar)
        self._find_open = next_open
        try:
            find = self.query_one("#library-conversation-reader-find", Input)
            find_nav = self.query_one("#library-conversation-find-navigation")
            find_pos = self.query_one("#library-conversation-find-position", Static)
            find_toggle = self.query_one(
                "#library-conversation-reader-find-toggle", Button
            )
        except (NoMatches, QueryError):
            return next_open
        if not next_open:
            if find.value:
                find.value = ""
            find_visible = False
        else:
            find_visible = True
        find.display = find_visible
        find_nav.display = find_visible
        find_pos.display = find_visible
        find_toggle.label = "✓ Find" if find_visible else "Find"
        find_toggle.set_class(find_visible, "is-active")
        if find_visible:
            find.focus()
        elif find.has_focus:
            try:
                self.query_one("#library-conversation-reader-read", Button).focus()
            except (NoMatches, QueryError):
                pass
        return find_visible

    @on(Button.Pressed, "#library-conversation-find-previous")
    @on(Button.Pressed, "#library-conversation-find-next")
    def move_find_match(self, event: Button.Pressed) -> None:
        """Cycle matches in the exact loaded transcript without changing sessions.

        Args:
            event: Previous/next press consumed by this Reader.
        """
        event.stop()
        matches = self.state.find_matches
        if (
            not self.state.loaded_actions_eligible
            or not self.state.find_complete
            or not matches
        ):
            return
        direction = -1 if (event.button.id or "").endswith("previous") else 1
        previous = (
            self._pending_find_navigation_index
            if self._pending_find_navigation_index is not None
            else self._find_navigation_index
        )
        self._pending_find_navigation_index = (
            (len(matches) - 1 if direction < 0 else 0)
            if previous < 0
            else (previous + direction) % len(matches)
        )
        self._finish_find_navigation()

    def _finish_find_navigation(self) -> None:
        """Publish a position only after its current transcript row is revealed."""
        index = self._pending_find_navigation_index
        if index is None or not self.state.loaded_actions_eligible:
            return
        matches = self.state.find_matches
        if not self.state.find_complete or index >= len(matches):
            return
        match = matches[index]
        if not self.focus_find_match(match.message_id):
            return
        self._pending_find_navigation_index = None
        self._find_navigation_index = index
        self.query_one("#library-conversation-find-position", Static).update(
            f"Match {index + 1} of {len(matches)} · message {match.message_index + 1}"
        )

    async def _sync_messages(self, generation: int) -> None:
        """Mount or patch stable message rows after the current compose settles."""
        if generation != self._message_sync_generation or not self.is_mounted:
            return
        try:
            container = self.query_one(
                "#library-conversation-reader-messages", VerticalScroll
            )
        except (NoMatches, QueryError):
            return
        mounted = {
            str(getattr(row, "message_id", "")): row
            for row in container.children
            if getattr(row, "message_id", None)
        }
        desired_ids = {message.message_id for message in self.state.messages}
        stale = [
            row for message_id, row in mounted.items() if message_id not in desired_ids
        ]
        if stale:
            await container.remove_children(stale)
        for message in self.state.messages:
            row = mounted.get(message.message_id)
            if row is None or not row.is_mounted:
                await container.mount(self._message_widget(message))
            else:
                row.update(self._message_copy(message))
        if generation == self._message_sync_generation and self.is_mounted:
            self._finish_find_navigation()
            self.post_message(
                self.MessagesSynced(self.state.generation, self.state.find_query)
            )

    def focus_find_match(self, message_id: str) -> bool:
        """Focus and reveal one stable message reference."""
        for row in self.query(".library-conversation-reader-message"):
            if getattr(row, "message_id", None) == message_id:
                row.focus(scroll_visible=False)
                self.call_after_refresh(self._reveal_reader_focus, row)
                return True
        return False

    # -- TASK-34000.35 final review M1: one close step for every close path --
    # PR #4026's ``toggle_find_bar`` hides the bar without telling anyone, so
    # the screen could neither end the search nor place focus. Every close --
    # Ctrl+F from the box, its navigation or anywhere else, the toggle (even
    # over a box emptied by hand), Escape, a different conversation -- flips
    # the toggle's label to "Find" in Read mode, so the reader watches that
    # one reactive and announces the close; the screen runs one close step.
    # Kept apart from #4026's lines; once it lands, ``toggle_find_bar`` can
    # post this message itself.

    class FindClosed(Message):
        """The transcript Find bar closed; the screen ends the search."""

    def _find_bar_closed(self) -> bool:
        """Whether Read mode shows no Find bar (a close, not Info mode)."""
        finds = self.query("#library-conversation-reader-find")
        return self.state.mode == "read" and bool(finds) and not finds.first().display

    @on(events.Mount)
    def _watch_the_find_toggle(self) -> None:
        """Runs beside ``on_mount``: the toggle exists once compose is done."""
        for toggle in self.query("#library-conversation-reader-find-toggle"):
            self.watch(toggle, "label", self._announce_a_find_close, init=False)

    def _announce_a_find_close(self) -> None:
        """The label flipped; only a flip to closed in Read mode is a close."""
        if self._find_bar_closed():
            self.post_message(self.FindClosed())
