"""Bounded Character conversation browser for the Console Context rail."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, ClassVar

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.compose import compose
from textual.containers import Vertical
from textual.css.query import NoMatches, QueryError
from textual.events import Click, DescendantBlur, DescendantFocus, Key
from tldw_chatbook.Utils.input_validation import escape_markup
from textual.widgets import Button, Input, Static

from ...Character_Chat.character_conversation_navigation import (
    CharacterConversationGroup,
    CharacterConversationKey,
    CharacterConversationRow,
    ResolvedLocalCharacterKey,
    serialize_character_conversation_key,
)
from ...UI.Console_Modules.character_context import (
    ConsoleCharacterContextController,
    ConsoleCharacterContextState,
    ConsoleCharacterFocusIdentity,
    ConsoleCharacterOperationPhase,
    console_character_unavailable_reason_copy,
)
from ...Utils.input_validation import CONSOLE_SWITCHER_QUERY_MAX_LENGTH
from ...Workspaces.conversation_browser_state import format_console_relative_age
from .console_bounded_section import ConsoleBoundedSection

CONSOLE_CHARACTER_CONTEXT_ID = "console-character-context"
CONSOLE_CHARACTER_SEARCH_ID = "console-character-search"


def _identity_digest(payload: object) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


class CharacterConversationButton(Button):
    """Native row button whose single click selects and double click opens."""

    BINDINGS: ClassVar[list[Binding]] = [
        Binding("enter,space", "press", "Open chat", show=False)
    ]

    def __init__(
        self, *args: Any, row: CharacterConversationRow, **kwargs: Any
    ) -> None:
        super().__init__(*args, **kwargs)
        self.character_row = row
        self.progress_base_label = str(self.label)
        self.progress_count = 0

    async def _on_click(self, event: Click) -> None:
        event.prevent_default()
        event.stop()
        self.focus()
        if event.chain >= 2 and not self.disabled:
            self.press()


class CharacterGroupButton(Button):
    """Native accordion heading with conventional Enter and Space toggles."""

    BINDINGS: ClassVar[list[Binding]] = [
        Binding("enter,space", "press", "Toggle group", show=False)
    ]


class ConsoleCharacterContext(Vertical):
    """Always-mounted, local-only Character browser without a nested scroller."""

    BINDINGS: ClassVar[list[Binding]] = [
        Binding("escape", "clear_search", "Clear search", show=False)
    ]

    def __init__(
        self,
        controller: ConsoleCharacterContextController,
        *,
        identity_state: Static | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(id=CONSOLE_CHARACTER_CONTEXT_ID, **kwargs)
        self._controller = controller
        self._state = controller.state
        self._identity_state = identity_state
        # Textual owns _task for its message pump and awaited DOM removal.
        self._controller_task: asyncio.Task[Any] | None = None
        self._browse_focus: ConsoleCharacterFocusIdentity | None = None
        self._search_text = ""  # as typed: the controller's query is trimmed
        # Escape on an open search returns focus to the browse position; every
        # other render leaves it in the box, where the user may still type.
        self._leaving_search = False
        self._recompose_generation = 0
        self._focus_intent_generation = 0
        self._pending_focus_restore: ConsoleCharacterFocusIdentity | None = None
        # TASK-35970: a snapshot arrived while the browser could not be seen
        # and is not rendered yet. compose() renders the newest one.
        self._render_deferred = False
        # The event loop keeps only weak references to tasks: hold each render
        # until it finishes, so its done-callback (the rail's settle) runs.
        self._render_tasks: set[asyncio.Task[None]] = set()

    @property
    def state(self) -> ConsoleCharacterContextState:
        return self._state

    @staticmethod
    def group_dom_id(key: CharacterConversationKey) -> str:
        """Return a stable DOM id derived from the complete typed key."""

        digest = _identity_digest(serialize_character_conversation_key(key))
        return f"console-character-group-{digest}"

    @staticmethod
    def row_dom_id(row_key: str) -> str:
        """Return a stable DOM id derived from the repository row identity."""

        return f"console-character-row-{_identity_digest({'row_key': row_key})}"

    @staticmethod
    def action_dom_id(role: str, key: CharacterConversationKey) -> str:
        """Return a stable DOM id for a group-scoped action."""

        digest = _identity_digest(serialize_character_conversation_key(key))
        return f"console-character-{role}-{digest}"

    def on_mount(self) -> None:
        self.watch(self.screen, "focused", self._observe_focus_intent)
        self._start(self._controller.refresh_if_scope_changed())
        self.set_interval(0.5, self._sync_progress_counts)

    def _sync_progress_counts(self) -> None:
        """Refresh literal counts without collecting reports or rebuilding focus."""
        # The owning Console screen is reusable (suspended, not unmounted,
        # on navigation away): keep the 2Hz sweep from walking every
        # CharacterConversationButton while another screen is current.
        # Same currency gate the Console's own pollers use.
        if not self.is_attached:
            return
        screen = self.screen
        if screen is None or screen is not self.app.screen:
            return
        # A collapsed section's rows wait for it to open (TASK-35970); a
        # count written now would request a layout no one can see.
        if not self._presented():
            return
        for button in self.query(CharacterConversationButton):
            count = self._controller.pending_progress_count(button.character_row)
            if count != button.progress_count:
                button.progress_count = count
                prefix = f"Progress: {count} · " if count else ""
                # progress_base_label is the PARSED (plain) title, so a
                # title containing markup like [TODO] or [/b] must be set
                # as Text on BOTH the label and the tooltip -- assigning a
                # raw str to the markup-enabled tooltip dropped [TODO] and
                # could raise MarkupError on [/b] (TASK-32802 / Qodo #2).
                button.label = Text(prefix + button.progress_base_label)
                button.tooltip = Text(prefix + button.progress_base_label)

    def _observe_focus_intent(self, old: Any, new: Any) -> None:
        """External focus wins; pruning the owning node is not a new intent."""
        if new is not None and new is not self and self not in new.ancestors:
            self._focus_intent_generation += 1
            self._pending_focus_restore = None

    def _start(self, coroutine: Any) -> None:
        worker = self.run_worker(
            coroutine,
            group="console-character-context-refresh",
            exclusive=False,
            exit_on_error=False,
        )
        self._controller_task = worker._task

    async def on_unmount(self) -> None:
        """Join this widget's actual readers before its DOM lifetime ends."""
        from ...UI.Console_Modules.view_workers import (
            capture_console_view_workers,
            drain_console_view_workers,
        )

        await drain_console_view_workers(capture_console_view_workers(self.app, self))

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        if action == "clear_search":
            return bool(
                self._state.query
                or self._search_text  # spaces alone make no query
                or self._state.phase is ConsoleCharacterOperationPhase.OPENING
            )
        return True

    def action_clear_search(self) -> None:
        """Clear search or cancel an activation before its commit point."""

        if self._state.phase is ConsoleCharacterOperationPhase.OPENING:
            self._controller.cancel_activation()
            return
        if self._state.query or self._search_text:
            self._leaving_search = bool(self._state.query)
            try:
                self.query_one(f"#{CONSOLE_CHARACTER_SEARCH_ID}", Input).value = ""
            except (NoMatches, QueryError):
                self._start(self._controller.search(""))

    @staticmethod
    def _focus_identity(widget: object) -> ConsoleCharacterFocusIdentity | None:
        identity = getattr(widget, "character_focus_identity", None)
        return identity if isinstance(identity, ConsoleCharacterFocusIdentity) else None

    def _presented(self) -> bool:
        """Whether the browser can be seen: it and every ancestor are displayed."""
        return all(node.display for node in self.ancestors_with_self)

    def on_show(self) -> None:
        """Render a snapshot deferred while an ancestor hid the browser."""
        self.render_deferred()

    def render_deferred(self, on_rendered: Callable[[], None] | None = None) -> bool:
        """Render the newest snapshot if one arrived while the browser was hidden.

        TASK-35970. The rail calls this as the Character section opens, before
        its body is displayed, so the first frame already shows the newest
        snapshot; ``on_show`` covers any other ancestor that hid it.

        Args:
            on_rendered: Called once the render has finished (or given up).

        Returns:
            True when a render was started, and ``on_rendered`` will be called.
        """
        if not self._render_deferred or not self.is_attached:
            return False
        if not self.app.screen_stack:
            return False
        self._render_deferred = False
        self._sync_identity_line()
        self._recompose_generation += 1
        task = self._spawn_render(
            self._render_deferred_snapshot(
                self._recompose_generation, self._focus_intent_generation
            )
        )
        if on_rendered is not None:
            task.add_done_callback(lambda _task: on_rendered())
        return True

    async def _render_deferred_snapshot(
        self, generation: int, focus_intent_generation: int
    ) -> None:
        await self._recompose_and_restore(
            generation, None, None, focus_intent_generation
        )
        # The sweep paused while hidden; the new rows start at 0 until its
        # next tick. Write the counts now so the opened section is current.
        self._sync_progress_counts()

    def _spawn_render(self, coroutine: Any) -> asyncio.Task[None]:
        task = asyncio.create_task(coroutine)
        self._render_tasks.add(task)
        task.add_done_callback(self._render_tasks.discard)
        return task

    def sync_state(self, state: ConsoleCharacterContextState) -> None:
        """Apply one complete snapshot and semantically restore focus/scroll."""

        if not self.is_attached or not self.app.screen_stack or state == self._state:
            return
        if not self._presented():
            # TASK-35970: every send ends with a Character refresh that
            # publishes Refreshing..., then its result. Recomposing for each
            # while the section is collapsed cost two whole-screen reflows
            # per send for a browser no one could see. Keep the newest
            # snapshot (``state`` and the controller stay current) and render
            # it when the section opens.
            self._state = state
            self._render_deferred = True
            return
        current_focus = (
            self._focus_identity(self.app.focused) if self.is_mounted else None
        )
        self._state = state
        self._sync_identity_line()
        restore = state.restore_focus or current_focus
        if restore is None and self.app.focused is None:
            restore = self._pending_focus_restore
        self._pending_focus_restore = restore
        self._recompose_generation += 1
        generation = self._recompose_generation
        self._spawn_render(
            self._recompose_and_restore(
                generation,
                restore,
                state.restore_scroll_offset,
                self._focus_intent_generation,
            )
        )

    async def _recompose_and_restore(
        self,
        generation: int,
        focus: ConsoleCharacterFocusIdentity | None,
        scroll_offset: int | None,
        focus_intent_generation: int,
    ) -> None:
        """Restore only after Textual has mounted the new semantic projection."""

        if not self.is_attached or not self.app.screen_stack:
            return
        focused = self.app.focused
        if (
            focused is not None
            and self in focused.ancestors
            # The render keeps the search box: its keys must keep arriving.
            and focused is not self._mounted_search()
        ):
            if focus is None:
                # Focus entered the browser after this render was scheduled
                # (a Roleplay/Library return focuses search as it opens the
                # section, TASK-35970): keep it rather than prune it to None.
                focus = self._focus_identity(focused)
            # Avoid Textual's automatic external fallback while pruning the
            # old node. A real subsequent external focus still advances intent.
            self.screen.set_focus(None)
        await self.recompose()
        self._remeasure_section()
        if (
            self.is_attached
            and bool(self.app.screen_stack)
            and generation == self._recompose_generation
            and focus_intent_generation == self._focus_intent_generation
        ):
            search = self._mounted_search()
            in_box = search is not None and search is self.app.focused
            if in_box and not self._leaving_search:
                focus = None  # The user is in the box: leave them there.
            if not self._state.query:
                self._leaving_search = False
            self._restore_browse_position(focus, scroll_offset)
            self._pending_focus_restore = None

    def _remeasure_section(self) -> None:
        """Have the rail section holding this browser measure the new rows.

        Its own passes can run before those rows are laid out, and a kept
        search box moves no focus, which used to cause a later one.
        """
        for ancestor in self.ancestors:
            if isinstance(ancestor, ConsoleBoundedSection):
                ancestor.request_reconcile()
                return

    def _mounted_search(self) -> Input | None:
        """The mounted search box, which a render keeps."""
        for child in self.children:
            if isinstance(child, Input) and not child._pruning:
                return child  # The section's only direct Input child.
        return None

    async def recompose(self) -> None:
        """Rebuild what is below the search box; the box itself stays mounted.

        TASK-49342: every typed letter publishes at least twice. Replacing the
        box each time lost the letters typed until the new one had focus.
        """
        search = self._mounted_search()
        if search is None:
            await super().recompose()
            return
        async with self.batch():
            await self.remove_children(
                [
                    child
                    for child in self.children
                    if child is not search and not child.has_class("-textual-system")
                ]
            )
            if not self.is_attached or self._pruning:
                return
            text = self._search_box_text()
            # A focused box can be a key ahead of the state: never write to it.
            if search is not self.app.focused and search.value != text:
                with search.prevent(Input.Changed):
                    search.value = text
            await self.mount_all(compose(self, self._compose_below_search()))

    def _search_box_text(self) -> str:
        """The query as typed, or the state's own when they differ."""
        typed = self._search_text
        return typed if typed.strip() == self._state.query else self._state.query

    def _outer_scroll(self) -> Any | None:
        try:
            return self.screen.query_one("#console-left-rail-body")
        except (NoMatches, QueryError):
            return None

    def _resolve_focus_id(self, identity: ConsoleCharacterFocusIdentity | None) -> str:
        groups = self._state.groups
        keys = {group.key for group in groups}
        if identity is not None:
            if identity.role == "search":
                return CONSOLE_CHARACTER_SEARCH_ID
            if identity.role == "row" and identity.row_key:
                rows = (
                    *self._state.search_rows,
                    *(row for group in groups for row in group.rows),
                )
                if any(row.row_key == identity.row_key for row in rows):
                    return self.row_dom_id(identity.row_key)
            if identity.group_key in keys:
                return self.group_dom_id(identity.group_key)
        fallback = self._state.expanded_key
        if fallback not in keys:
            fallback = next((group.key for group in groups if group.is_current), None)
        if fallback is None and groups:
            fallback = groups[0].key
        if fallback is not None:
            return self.group_dom_id(fallback)
        return CONSOLE_CHARACTER_SEARCH_ID

    def _restore_browse_position(
        self,
        focus: ConsoleCharacterFocusIdentity | None,
        scroll_offset: int | None,
    ) -> None:
        if focus is not None:
            try:
                self.query_one(f"#{self._resolve_focus_id(focus)}").focus()
            except (NoMatches, QueryError):
                if self._state.query:  # the focused result row is gone
                    for box in self.query(f"#{CONSOLE_CHARACTER_SEARCH_ID}"):
                        box.focus()
        outer = self._outer_scroll()
        if outer is not None and scroll_offset is not None:
            outer.scroll_to(y=scroll_offset, animate=False, immediate=True, force=True)

    def _restore_focus(self, identity: ConsoleCharacterFocusIdentity) -> None:
        self._restore_browse_position(identity, None)

    @staticmethod
    def _row_label(row: CharacterConversationRow) -> str:
        # TASK-32802.3: `Button.label` markup-parses in Textual 8 whatever the
        # widget's markup flag says, and these labels are also used verbatim as
        # tooltips, which render through a markup-on Static. A chat titled
        # `[TODO] plan` rendered as ` plan` and one containing `[/b]` raised
        # MarkupError inside compose, taking the whole rail down. The escape
        # lives here, in the one place each label is built, so both the button
        # and its tooltip get it.
        suffix = " · current" if row.is_current else ""
        return f"{escape_markup(row.title or 'Untitled chat')}{suffix}"

    @staticmethod
    def _search_row_label(row: CharacterConversationRow) -> str:
        age = format_console_relative_age(row.last_modified, now=datetime.now(UTC))
        suffix = f" · {age}" if age else ""
        return (
            f"{escape_markup(row.title or 'Untitled chat')}\n"
            f"{escape_markup(row.character_label)}\nLocal{suffix}"
        )

    @staticmethod
    def _group_label(group: CharacterConversationGroup, expanded: bool) -> str:
        glyph = "▾" if expanded else "▸"
        current = " · current" if group.is_current else ""
        return (
            f"{glyph} {escape_markup(group.character_label)} · "
            f"{group.total} chats{current}"
        )

    def _reason_for(self, row: CharacterConversationRow) -> str:
        detail = self._state.unavailable_detail(row.row_key)
        return (
            detail.reason_copy
            if detail is not None
            else console_character_unavailable_reason_copy(row.unavailable_reason)
        )

    def _sync_identity_line(self) -> None:
        if self._identity_state is None:
            return
        scope = self._state.scope_fingerprint
        has_current = scope is not None and scope.current_character_id is not None
        if not has_current:
            copy = "No current character · Local · No open chat"
        else:
            character = scope.current_character_label or "Current character"
            open_copy = "Open" if scope.open_conversation_id else "No open chat"
            copy = f"{character} · Local · {open_copy}"
        # TASK-33620.15.7: a state change rarely changes this line; unchanged
        # copy must not request a whole-screen layout.
        if self._identity_state.content != copy:
            self._identity_state.update(copy)
        # The line is markup=False; its tooltip parses markup (TASK-46328).
        self._identity_state.tooltip = escape_markup(copy)

    def _compose_unavailable_detail(
        self, row: CharacterConversationRow
    ) -> ComposeResult:
        detail = self._state.unavailable_detail(row.row_key)
        reason = detail.reason_copy if detail is not None else self._reason_for(row)
        yield Static(reason, id="console-character-unavailable-reason", markup=False)
        opening = (
            self._state.phase is ConsoleCharacterOperationPhase.REPAIRING
            and self._state.operation_row_key == row.row_key
        )
        open_button = Button(
            "Opening Library…" if opening else "Open in Library",
            id="console-character-open-library",
            classes="console-character-action",
            compact=True,
            disabled=opening,
        )
        open_button.character_row = row
        open_button.character_unavailable_action = "open"
        yield open_button
        if detail is not None and detail.can_repair:
            repair = Button(
                "Opening repair…" if opening else "Repair in Library",
                id="console-character-repair-library",
                classes="console-character-action",
                compact=True,
                disabled=opening,
            )
            repair.character_row = row
            repair.character_unavailable_action = "repair"
            yield repair

    def _compose_group(self, group: CharacterConversationGroup) -> ComposeResult:
        expanded = self._state.expanded_key == group.key
        identity = ConsoleCharacterFocusIdentity("group", group_key=group.key)
        header = CharacterGroupButton(
            self._group_label(group, expanded),
            id=self.group_dom_id(group.key),
            classes="console-character-group",
            compact=True,
        )
        header.character_group = group
        header.character_focus_identity = identity
        header.tooltip = self._group_label(group, expanded).lstrip("▾▸ ")
        yield header
        if not expanded:
            return
        if not group.rows:
            yield Static(
                f"No chats with {group.character_label} yet",
                classes="console-character-empty",
                markup=False,
            )
            if group.is_current and isinstance(group.key, ResolvedLocalCharacterKey):
                start = Button(
                    "Start in Console",
                    id=self.action_dom_id("start", group.key),
                    classes="console-character-action",
                    compact=True,
                )
                start.character_group = group
                yield start
        for row in group.rows[:5]:
            selected = self._state.selected_unavailable_row_key == row.row_key
            label = self._row_label(row)
            if row.unresolved is not None:
                label = f"{label} · {self._reason_for(row)}"
            opening = (
                self._state.phase is ConsoleCharacterOperationPhase.OPENING
                and self._state.operation_row_key == row.row_key
            )
            if opening:
                label = f"{label} · Opening…"
            button = CharacterConversationButton(
                label,
                row=row,
                id=self.row_dom_id(row.row_key),
                classes=(
                    "console-character-row -opening"
                    if opening
                    else "console-character-row"
                ),
                compact=True,
            )
            button.character_focus_identity = ConsoleCharacterFocusIdentity(
                "row", group_key=group.key, row_key=row.row_key
            )
            button.tooltip = label
            yield button
            if row.unresolved is not None and selected:
                yield from self._compose_unavailable_detail(row)
        if group.total:
            action_label = (
                f"View all {group.total} in Roleplay"
                if isinstance(group.key, ResolvedLocalCharacterKey)
                else f"View all {group.total} in Library"
            )
            action = Button(
                action_label,
                id=self.action_dom_id("view-all", group.key),
                classes="console-character-action",
                compact=True,
            )
            action.character_group = group
            action.tooltip = action_label
            yield action

    def _compose_search_rows(self) -> ComposeResult:
        if not self._state.search_rows:
            yield Static(
                "No local character chats match",
                classes="console-character-empty",
                markup=False,
            )
        for row in self._state.search_rows[:8]:
            label = self._search_row_label(row)
            if row.unresolved is not None:
                label = f"{label} · {self._reason_for(row)}"
            opening = (
                self._state.phase is ConsoleCharacterOperationPhase.OPENING
                and self._state.operation_row_key == row.row_key
            )
            if opening:
                label = f"{label} · Opening…"
            button = CharacterConversationButton(
                label,
                row=row,
                id=self.row_dom_id(row.row_key),
                classes=(
                    "console-character-row console-character-search-row -opening"
                    if opening
                    else "console-character-row console-character-search-row"
                ),
                compact=True,
            )
            button.character_focus_identity = ConsoleCharacterFocusIdentity(
                "row", row_key=row.row_key
            )
            button.tooltip = label
            yield button

    def compose(self) -> ComposeResult:
        search = Input(
            value=self._search_box_text(),
            placeholder="Search chats",
            name="Global Keyword search over local character chats",
            id=CONSOLE_CHARACTER_SEARCH_ID,
            max_length=CONSOLE_SWITCHER_QUERY_MAX_LENGTH,
            # A programmatic refocus must not select the query: the next key
            # typed would replace it.
            select_on_focus=False,
        )
        search.character_focus_identity = ConsoleCharacterFocusIdentity("search")
        search.tooltip = "Global Keyword search over local character chats"
        yield search
        yield from self._compose_below_search()

    def _compose_below_search(self) -> ComposeResult:
        """Everything a render rebuilds, from the newest snapshot."""
        self._render_deferred = False
        self._sync_identity_line()

        if self._state.phase is ConsoleCharacterOperationPhase.REFRESHING:
            yield Static(
                "Refreshing local character chats…",
                id="console-character-loading",
                markup=False,
            )
            return
        if self._state.phase is ConsoleCharacterOperationPhase.SEARCHING:
            yield Static(
                "Searching local character chats…",
                id="console-character-loading",
                markup=False,
            )
            return
        if self._state.error:
            yield Static(self._state.error, id="console-character-error", markup=False)
            yield Button("Retry", id="console-character-retry", compact=True)
            return
        if self._state.query:
            yield from self._compose_search_rows()
            if self._controller.query_handoff_available:
                yield Button(
                    "Continue search in Character chats",
                    id="console-character-query-handoff",
                    compact=True,
                    tooltip="Continue this exact local Keyword query in Ctrl+K",
                )
            return
        if not self._state.groups:
            yield Static(
                "No character chats yet",
                classes="console-character-empty",
                markup=False,
            )
            yield Button(
                "Open Roleplay", id="console-character-open-roleplay", compact=True
            )
            return
        for group in self._state.groups[:4]:
            yield from self._compose_group(group)

    @on(Input.Changed, f"#{CONSOLE_CHARACTER_SEARCH_ID}")
    def _search_changed(self, event: Input.Changed) -> None:
        from ...Utils.input_validation import (
            CONSOLE_SWITCHER_QUERY_MAX_LENGTH,
            validate_console_switcher_query,
        )

        try:
            query = validate_console_switcher_query(event.value).strip()
        except ValueError:
            event.input.value = self._state.query
            self.notify(
                f"Search must be text, at most {CONSOLE_SWITCHER_QUERY_MAX_LENGTH} "
                "characters. Previous search kept.",
                severity="warning",
            )
            return
        self._search_text = event.value
        if query:
            self._leaving_search = False
        if query == self._state.query:
            return
        if query and not self._state.query:
            outer = self._outer_scroll()
            focused = self.app.focused
            self._controller.capture_browse(
                focus=self._browse_focus or self._focus_identity(focused),
                scroll_offset=int(getattr(outer, "scroll_y", 0) or 0),
            )
        self._start(self._controller.search(query))

    def on_descendant_blur(self, event: DescendantBlur) -> None:
        """Remember the last stable browse target before focus enters search."""

        identity = self._focus_identity(event.widget)
        if not self._state.query and identity is not None and identity.role != "search":
            self._browse_focus = identity

    def on_descendant_focus(self, event: DescendantFocus) -> None:
        """Select unavailable detail without treating focus as activation."""

        row = getattr(event.widget, "character_row", None)
        if (
            isinstance(row, CharacterConversationRow)
            and row.unresolved is not None
            and self._state.selected_unavailable_row_key != row.row_key
        ):
            self._controller.select_unavailable(row.row_key)
            self.sync_state(self._controller.state)

    @on(Button.Pressed)
    def _button_pressed(self, event: Button.Pressed) -> None:
        button = event.button
        group = getattr(button, "character_group", None)
        if button.id == "console-character-retry":
            self._start(
                self._controller.search(self._state.query)
                if self._state.query
                else self._controller.refresh()
            )
            return
        if button.id == "console-character-open-roleplay":
            self._controller.open_roleplay_home()
            return
        if button.id == "console-character-query-handoff":
            self._controller.handoff_query(self._state.query)
            return
        if isinstance(button, CharacterGroupButton) and group is not None:
            identity = ConsoleCharacterFocusIdentity("group", group_key=group.key)
            self._controller.toggle_group(group.key)
            self.sync_state(self._controller.state)
            self.call_after_refresh(self._restore_focus, identity)
            return
        if button.id and button.id.startswith("console-character-start-") and group:
            self._start(self._controller.start_current(group))
            return
        if button.id and button.id.startswith("console-character-view-all-") and group:
            self._start(self._controller.view_group(group))
            return
        unavailable_action = getattr(button, "character_unavailable_action", "")
        row = getattr(button, "character_row", None)
        if unavailable_action and isinstance(row, CharacterConversationRow):
            if row.unresolved is None:
                return
            route = (
                self._controller.repair_unavailable
                if unavailable_action == "repair"
                else self._controller.open_unavailable
            )
            self._start(route(row.unresolved, row_key=row.row_key))
            return
        if isinstance(button, CharacterConversationButton):
            if self._state.phase is ConsoleCharacterOperationPhase.OPENING:
                return
            row = button.character_row
            if row.target is not None:
                self._start(self._controller.activate(row.target, row_key=row.row_key))
            elif row.unresolved is not None:
                self._start(
                    self._controller.open_unavailable(
                        row.unresolved, row_key=row.row_key
                    )
                )

    def on_key(self, event: Key) -> None:
        focused = self.app.focused
        group = getattr(focused, "character_group", None)
        if group is not None and event.key in {"left", "right"}:
            expanded = self._state.expanded_key == group.key
            if (event.key == "left" and expanded) or (
                event.key == "right" and not expanded
            ):
                event.stop()
                identity = self._focus_identity(focused)
                self._controller.toggle_group(group.key)
                self.sync_state(self._controller.state)
                if identity is not None:
                    self.call_after_refresh(self._restore_focus, identity)
            return
        if event.key == "escape" and self.check_action("clear_search", ()):
            event.stop()
            self.action_clear_search()
