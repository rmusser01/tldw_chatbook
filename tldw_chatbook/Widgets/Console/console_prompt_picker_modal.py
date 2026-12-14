"""Console prompt picker modal.

Lets the user search saved prompts and pick one, either to insert its
``user_prompt`` body into the Console composer (``/prompt``, mode
``"insert"``) or to apply its ``system_prompt`` as the session's system
prompt (``/system``, mode ``"apply-system"``). The caller (Tasks 12/14)
supplies an already-adapted ``prompt_search`` closure over the scope
service's ``search_prompts`` seam (Task 6) -- this widget never reaches into
the scope service directly.

Keyboard-first: the filter ``Input`` keeps focus for the whole session; Up/Down
move a synthetic highlighted-row index (``Input`` has no arrow-key bindings in
this Textual version, so the raw key bubbles here); Enter activates the
highlighted row via ``Input.Submitted`` (Input consumes the raw Enter key
itself, so the codebase's established idiom is listening for the bubbled
message rather than intercepting the key). Esc dismisses with ``None`` via the
inherited ``ModalScreen`` binding pattern used by every sibling Console modal.

Row ``Button`` widgets and the results ``VerticalScroll`` are both
``can_focus = False``: real DOM focus must never land on a row. If it did, Up/Down would
still visually nudge the highlight (``on_key`` below intercepts those
unconditionally, ahead of any widget's own ``BINDINGS``), but Enter would
instead re-trigger *that stale focused row's own* built-in ``enter -> press``
binding rather than the currently-highlighted one -- silently desyncing
"what's highlighted" from "what Enter selects" the moment a row is ever
clicked. Keeping the ``Input`` as the sole focusable/focused widget avoids the
whole class of desync; every row (re)render and every blocked-row refusal
explicitly refocuses it via ``_focus_filter_input``.

Note: this screen only dismisses; the CALLER is responsible for returning
focus to the Console composer afterwards (mirrors how ``ConsoleSettingsModal``
and ``ConsoleSaveAsModal`` leave focus restoration to their callers).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Awaitable, Callable, Optional

from tldw_chatbook.Utils.input_validation import escape_markup
from textual import events, on
from textual.app import ComposeResult
from textual.containers import Vertical, VerticalScroll
from textual.css.query import NoMatches, QueryError
from textual.screen import ModalScreen
from textual.timer import Timer
from textual.widgets import Button, Input, Static

from tldw_chatbook.Widgets.modal_dismissal import SafeModalDismissMixin

PromptSearch = Callable[[str], Awaitable[list[Mapping[str, object]]]]

MODE_INSERT = "insert"
MODE_APPLY_SYSTEM = "apply-system"
_VALID_MODES = (MODE_INSERT, MODE_APPLY_SYSTEM)

FILTER_INPUT_ID = "console-prompt-picker-filter"
MODAL_ID = "console-prompt-picker-modal"
RESULTS_CONTAINER_ID = "console-prompt-picker-results"
REASON_STATIC_ID = "console-prompt-picker-reason"
EMPTY_STATIC_ID = "console-prompt-picker-empty"
HINT_STATIC_ID = "console-prompt-picker-hint"
ROW_ID_PREFIX = "console-prompt-picker-row-"
ROW_CLASS = "console-prompt-picker-row"
ROW_HIGHLIGHTED_CLASS = "console-prompt-picker-row-highlighted"
ROW_BLOCKED_CLASS = "console-prompt-picker-row-blocked"

# FTS search debounce; ``prompt_search`` itself is expected to bound each
# page to <= 25 rows (Task 6's ``PromptScopeService.search_prompts``), this
# widget never asks for more nor trims a larger result set silently -- if the
# callable ever returned more than the bound, that's a caller bug to surface,
# not paper over here.
SEARCH_DEBOUNCE_SECONDS = 0.2

EMPTY_STORE_COPY = "No saved prompts yet — create them in Library ▸ Prompts."
FOOTER_HINT_COPY = "Enter select · Esc cancel"
NO_SYSTEM_PART_SUFFIX = " (no system part)"
NO_SYSTEM_PART_REASON = (
    "This prompt has no system part to apply as the session system prompt."
)
RECIPE_NOT_EXECUTABLE_REASON = (
    "Recipes are reusable structures, not executable prompts. Open Prompts, "
    "edit this Recipe as an unsaved Prompt copy, then save or apply the Prompt."
)
UNSUPPORTED_ARTIFACT_REASON = (
    "This artifact type is unsupported and cannot be used as a Prompt. "
    "Inspect it in Prompts and convert a supported copy first."
)

_MODE_TITLES = {
    MODE_INSERT: "Insert prompt",
    MODE_APPLY_SYSTEM: "Apply system prompt",
}


class ConsolePromptPickerModal(
    SafeModalDismissMixin, ModalScreen[Optional[Mapping[str, object]]]
):
    """Search and pick a saved prompt for the Console `/prompt`/`/system` commands."""

    BINDINGS = [("escape", "request_safe_cancel", "Cancel")]
    SAFE_MODAL_CONTENT = "#console-prompt-picker-modal"

    def __init__(
        self,
        *,
        mode: str,
        initial_query: str = "",
        prompt_search: PromptSearch,
    ) -> None:
        """Initialize the picker.

        Args:
            mode: Either ``"insert"`` (picking a prompt whose ``user_prompt``
                will be inserted) or ``"apply-system"`` (picking a prompt
                whose ``system_prompt`` will be applied; rows without one are
                shown but refuse selection).
            initial_query: Prefilled filter text (e.g. the ambiguous
                ``/prompt <args>`` the user typed), searched immediately on
                mount without waiting for the debounce.
            prompt_search: Async callable bound to the scope-service search
                seam (Task 6) by the caller; receives the settled filter text
                and returns a bounded (<=25), FTS-ranked list of normalized
                prompt detail mappings.

        Raises:
            ValueError: If ``mode`` isn't a recognized picker mode.
        """
        if mode not in _VALID_MODES:
            raise ValueError(f"Unsupported prompt picker mode: {mode!r}")
        super().__init__()
        self._mode = mode
        self._initial_query = initial_query
        self._prompt_search = prompt_search
        self._results: list[Mapping[str, object]] = []
        self._highlighted_index = 0
        self._last_query = initial_query
        self._search_debounce_timer: Timer | None = None
        self._search_token = 0

    def compose(self) -> ComposeResult:
        with Vertical(id=MODAL_ID):
            yield Static(_MODE_TITLES[self._mode], classes="console-modal-header")
            yield Input(
                value=self._initial_query,
                placeholder="Search prompts…",
                id=FILTER_INPUT_ID,
            )
            reason = Static("", id=REASON_STATIC_ID, markup=False)
            reason.display = False
            yield reason
            with VerticalScroll(id=RESULTS_CONTAINER_ID, can_focus=False):
                yield Static(
                    self._empty_copy(self._initial_query),
                    id=EMPTY_STATIC_ID,
                    markup=False,
                )
            yield Static(
                FOOTER_HINT_COPY,
                id=HINT_STATIC_ID,
                classes="console-transcript-action-guide",
                markup=False,
            )

    def on_mount(self) -> None:
        self._focus_filter_input()
        # The initial (possibly ambiguous-command-prefilled) query populates
        # the list right away -- only edits made *after* opening debounce.
        self._trigger_search(self._initial_query, debounce=False)

    def _focus_filter_input(self) -> None:
        # Keyboard-first invariant: the filter Input must keep DOM focus for
        # the *whole* session, or Up/Down and typed characters stop reaching
        # it (row Buttons are can_focus=False precisely so a click/Tab can
        # never strand focus on them instead -- see module docstring).
        try:
            self.query_one(f"#{FILTER_INPUT_ID}", Input).focus()
        except (NoMatches, QueryError):
            pass

    async def action_dismiss_picker(self) -> None:
        await self.request_safe_cancel(source="visible")

    @on(Input.Changed, f"#{FILTER_INPUT_ID}")
    def _filter_changed(self, event: Input.Changed) -> None:
        event.stop()
        self._trigger_search(event.value, debounce=True)

    @on(Input.Submitted, f"#{FILTER_INPUT_ID}")
    def _filter_submitted(self, event: Input.Submitted) -> None:
        # Input consumes the raw Enter keypress itself (bound to
        # action_submit) and re-emits it as this message; there is nothing
        # left for a parent on_key handler to intercept, so this is the
        # correct (and this codebase's established) place to react to Enter.
        event.stop()
        self._select_highlighted()

    def on_key(self, event: events.Key) -> None:
        # Input has no up/down bindings in this Textual version, so these
        # bubble here unconsumed while the filter keeps focus.
        if event.key == "down":
            event.stop()
            self._move_highlight(1)
        elif event.key == "up":
            event.stop()
            self._move_highlight(-1)

    @on(Button.Pressed, f".{ROW_CLASS}")
    def _row_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        button_id = event.button.id or ""
        for index, record in enumerate(self._results):
            if button_id == self._row_id(record, index):
                self._highlighted_index = index
                self._sync_highlight()
                self._select_record(record)
                return

    # -- search -----------------------------------------------------------

    def _trigger_search(self, query: str, *, debounce: bool) -> None:
        self._cancel_search_debounce()
        self._search_token += 1
        token = self._search_token
        if debounce:
            self._search_debounce_timer = self.set_timer(
                SEARCH_DEBOUNCE_SECONDS,
                lambda: self._start_debounced_search(query=query, token=token),
            )
        else:
            self._start_debounced_search(query=query, token=token)

    def _cancel_search_debounce(self) -> None:
        if self._search_debounce_timer is not None:
            self._search_debounce_timer.stop()
            self._search_debounce_timer = None

    def _start_debounced_search(self, *, query: str, token: int) -> None:
        self._search_debounce_timer = None
        self.run_worker(
            self._run_search(query=query, token=token),
            exclusive=True,
            group="console-prompt-picker-search",
        )

    async def _run_search(self, *, query: str, token: int) -> None:
        try:
            results = await self._prompt_search(query)
        except Exception:
            results = []
        if token != self._search_token:
            return  # A newer filter change superseded this in-flight search.
        self._last_query = query
        self._results = [
            record for record in (results or []) if self._is_executable_prompt(record)
        ]
        self._highlighted_index = 0
        await self._render_results()

    # -- rendering ----------------------------------------------------------

    @staticmethod
    def _empty_copy(query: str) -> str:
        cleaned = query.strip()
        if cleaned:
            return f'No prompts match "{cleaned}".'
        return EMPTY_STORE_COPY

    async def _render_results(self) -> None:
        try:
            container = self.query_one(f"#{RESULTS_CONTAINER_ID}", VerticalScroll)
        except (NoMatches, QueryError):
            return  # Modal was dismissed/unmounted while the search was in flight.
        # Awaited (mirrors ConsoleSessionSwitcherModal._refresh_results): the
        # removal must complete before mounting a same-id replacement, or a
        # DuplicateIds error can fire if the message pump hasn't caught up.
        await container.remove_children()
        self._hide_reason()
        if not self._results:
            await container.mount(
                Static(
                    self._empty_copy(self._last_query),
                    id=EMPTY_STATIC_ID,
                    markup=False,
                )
            )
            return
        await container.mount_all(
            self._build_row_button(index, record)
            for index, record in enumerate(self._results)
        )
        self._sync_highlight()
        # Rows may have just been (re)mounted; the filter Input must keep
        # focus regardless (see _focus_filter_input's docstring).
        self._focus_filter_input()

    def _build_row_button(self, index: int, record: Mapping[str, object]) -> Button:
        name = escape_markup(str(record.get("name") or "Untitled prompt"))
        blocked = self._is_blocked(record)
        label = f"{name}{NO_SYSTEM_PART_SUFFIX}" if blocked else name
        button = Button(label, id=self._row_id(record, index), classes=ROW_CLASS)
        # Non-focusable: a click/Tab must never strand real DOM focus on a
        # row. If it did, Up/Down would still nudge the synthetic highlight
        # (ModalScreen.on_key intercepts those unconditionally), but Enter
        # would instead re-trigger *this* Button's own built-in
        # `enter -> press` binding on whatever row last happened to hold
        # focus -- silently desynced from the visually highlighted row. The
        # filter Input stays the single source of truth for both real focus
        # and Enter-to-select (via Input.Submitted -> _select_highlighted).
        button.can_focus = False
        button.set_class(blocked, ROW_BLOCKED_CLASS)
        return button

    def _row_id(self, record: Mapping[str, object], index: int) -> str:
        # The widget DOM id only needs to be unique + a legal Textual
        # identifier -- it is NOT the record's own key. `record["id"]` can be
        # a caller-composite string like "local:prompt:7" (colon is illegal
        # in a Textual id and raises BadIdentifier at Button construction,
        # crashing the render worker). Only the raw int `local_id` (this
        # codebase's own row-id convention) is safe to use verbatim; anything
        # else falls back to the row's index, which is always unique and
        # legal within a single render pass. The actual record stays looked
        # up by this same key in `_row_pressed`, so selection is unaffected.
        local_id = record.get("local_id")
        if isinstance(local_id, int) and not isinstance(local_id, bool):
            return f"{ROW_ID_PREFIX}{local_id}"
        return f"{ROW_ID_PREFIX}{index}"

    def _is_blocked(self, record: Mapping[str, object]) -> bool:
        return self._mode == MODE_APPLY_SYSTEM and not self._has_system_part(record)

    @staticmethod
    def _is_recipe(record: Mapping[str, object]) -> bool:
        return str(record.get("artifact_type") or "prompt").casefold() == "recipe"

    @staticmethod
    def _is_executable_prompt(record: Mapping[str, object]) -> bool:
        return str(record.get("artifact_type") or "prompt").casefold() == "prompt"

    @staticmethod
    def _has_system_part(record: Mapping[str, object]) -> bool:
        return bool(str(record.get("system_prompt") or "").strip())

    # -- highlight / selection ------------------------------------------------

    def _move_highlight(self, delta: int) -> None:
        if not self._results:
            return
        self._highlighted_index = (self._highlighted_index + delta) % len(self._results)
        self._sync_highlight()

    def _sync_highlight(self) -> None:
        try:
            container = self.query_one(f"#{RESULTS_CONTAINER_ID}", VerticalScroll)
        except (NoMatches, QueryError):
            return
        for index, button in enumerate(container.query(Button)):
            is_highlighted = index == self._highlighted_index
            button.set_class(is_highlighted, ROW_HIGHLIGHTED_CLASS)
            if is_highlighted:
                button.scroll_visible(animate=False)

    def _select_highlighted(self) -> None:
        if not (0 <= self._highlighted_index < len(self._results)):
            return
        self._select_record(self._results[self._highlighted_index])

    def _select_record(self, record: Mapping[str, object]) -> None:
        if self._is_recipe(record):
            self._show_reason(RECIPE_NOT_EXECUTABLE_REASON)
            self._focus_filter_input()
            return
        if not self._is_executable_prompt(record):
            self._show_reason(UNSUPPORTED_ARTIFACT_REASON)
            self._focus_filter_input()
            return
        if self._is_blocked(record):
            self._show_reason(NO_SYSTEM_PART_REASON)
            # A blocked-row click/press keeps the modal open; refocus the
            # filter Input so Up/Down + typing both keep working afterwards
            # (see _focus_filter_input's docstring).
            self._focus_filter_input()
            return
        self._cancel_search_debounce()
        self.dismiss(record)

    def _show_reason(self, text: str) -> None:
        try:
            reason = self.query_one(f"#{REASON_STATIC_ID}", Static)
        except (NoMatches, QueryError):
            return
        reason.update(text)
        reason.display = True

    def _hide_reason(self) -> None:
        try:
            reason = self.query_one(f"#{REASON_STATIC_ID}", Static)
        except (NoMatches, QueryError):
            return
        reason.update("")
        reason.display = False
