"""Console character picker: choose a character, then choose where it lands.

task-1672: the Console shell strip's ``Character:``/``Assistant:`` chip is an
action chip (``ConsoleAssistantChip``). Activating it opens this modal, which
searches saved character cards and returns BOTH the chosen character and the
placement the user picked -- swap the current session, or start a fresh chat.

The two-step shape is deliberate (user decision, 2026-07-31): swapping a
character mid-conversation changes the system prompt the model sees while the
existing transcript stays on screen, and starting fresh loses the current
thread. Neither is right for every case, so the user says which, per pick.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Sequence

from textual import events
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.timer import Timer
from textual.widgets import Button, Input, Static

from tldw_chatbook.Utils.character_display_text import sanitize_character_display_label
from tldw_chatbook.Widgets.modal_dismissal import SafeModalDismissMixin

CharacterPlacement = Literal["swap", "new"]

#: Bounds the result list so a large card library cannot mount hundreds of
#: rows into a modal (the switcher modal caps its own list the same way).
CHARACTER_PICKER_MAX_RESULTS = 40
CHARACTER_PICKER_NAME_MAX_CHARACTERS = 180

#: Debounce for the search `Input` -- mirrors the console picker family's
#: 0.2 s shape (`console_prompt_picker_modal.py`). A full result refresh
#: removes and remounts up to `CHARACTER_PICKER_MAX_RESULTS` `Static` rows,
#: which should not happen on every keystroke (task-15476).
SEARCH_DEBOUNCE_SECONDS = 0.2


@dataclass(frozen=True)
class ConsoleCharacterChoice:
    """A picked character plus where the user wants to use it."""

    character_id: int
    name: str
    placement: CharacterPlacement


@dataclass(frozen=True)
class ConsoleCharacterOption:
    """One selectable character row."""

    character_id: int
    name: str
    description: str = ""


def filter_character_options(
    options: Sequence[ConsoleCharacterOption],
    query: str,
    *,
    limit: int = CHARACTER_PICKER_MAX_RESULTS,
) -> tuple[ConsoleCharacterOption, ...]:
    """Filter character options by a case-insensitive substring query.

    Name matches rank above description matches so typing a character's
    name never buries it under cards that merely mention it.

    Args:
        options: All selectable characters.
        query: The raw search text; blank returns the head of the list.
        limit: Maximum rows to return.

    Returns:
        Matching options, name-matches first, bounded by ``limit``.
    """
    # casefold(), not lower(): full Unicode case folding so names like
    # "STRASSE"/"Straße" match as documented (cubic PR #1153 P3).
    text = (query or "").strip().casefold()
    if not text:
        return tuple(options[:limit])
    primary = [o for o in options if text in o.name.casefold()]
    secondary = [
        o
        for o in options
        if text not in o.name.casefold() and text in (o.description or "").casefold()
    ]
    return tuple((primary + secondary)[:limit])


class _ClickableCharacterRow(Static):
    """Selectable result row that preserves ``Static`` identity while supporting clicks."""

    def __init__(self, label: str, *, option_index: int, **kwargs: Any) -> None:
        super().__init__(label, **kwargs)
        self.option_index = option_index

    def on_click(self, event: events.Click) -> None:
        event.stop()
        screen = self.screen
        if isinstance(screen, ConsoleCharacterPickerModal):
            screen._activate_row_index(self.option_index)


class ConsoleCharacterPickerModal(
    SafeModalDismissMixin, ModalScreen["ConsoleCharacterChoice | None"]
):
    """Search saved characters, then place the pick in this chat or a new one."""

    DEFAULT_CSS = """
    ConsoleCharacterPickerModal {
        align: center middle;
    }

    #console-character-picker {
        width: 72;
        max-width: 95%;
        height: 26;
        max-height: 90%;
        border: tall $tldw-boundary;
        background: $panel;
        color: $text;
        padding: 1 2;
    }

    #console-character-picker-results {
        height: 1fr;
        min-height: 3;
        margin: 1 0 0 0;
    }

    .console-character-picker-result {
        width: 100%;
        height: 1;
        min-height: 1;
        margin: 0;
    }

    #console-character-picker-preview {
        height: 1;
        margin: 1 0 0 0;
        color: $text-muted;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }

    #console-character-picker-placement {
        height: auto;
        margin: 1 0 0 0;
    }

    .console-character-picker-hint {
        color: $text-muted;
    }
    """

    BINDINGS = [
        ("escape", "request_safe_cancel", "Cancel"),
        ("down", "cursor_down", "Next"),
        ("up", "cursor_up", "Previous"),
    ]
    SAFE_MODAL_CONTENT = "#console-character-picker"

    def __init__(
        self,
        *,
        options: Sequence[ConsoleCharacterOption],
        current_character_id: int | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the picker.

        Args:
            options: Selectable characters, already loaded off-thread by the
                caller (this modal never touches the database itself).
            current_character_id: The session's current character, marked in
                the list so the user can see what they are replacing.
            **kwargs: Forwarded to ``ModalScreen``.
        """
        super().__init__(**kwargs)
        self._options = tuple(options)
        self._current_character_id = current_character_id
        self._results: tuple[ConsoleCharacterOption, ...] = ()
        self._selected_index = 0
        self._pending: ConsoleCharacterOption | None = None
        self._query_debounce_timer: Timer | None = None

    def compose(self) -> ComposeResult:
        with Vertical(id="console-character-picker"):
            yield Static("Choose character", classes="console-modal-header")
            yield Input(
                placeholder="Search characters…",
                id="console-character-picker-query",
            )
            yield VerticalScroll(id="console-character-picker-results")
            yield Static(
                "",
                id="console-character-picker-preview",
                classes="console-character-picker-hint",
                markup=False,
            )
            placement = Horizontal(id="console-character-picker-placement")
            placement.display = False
            with placement:
                yield Button("Swap in this chat", id="console-character-placement-swap")
                yield Button("Start new chat", id="console-character-placement-new")
            # markup=False: the hint interpolates a saved character name,
            # and a name containing "[red]…" would restyle or raise
            # (cubic PR #1153 P2).
            yield Static(
                "Enter picks a character, then choose where it lands.",
                id="console-character-picker-hint",
                classes="console-character-picker-hint",
                markup=False,
            )

    # Textual 8 composes same-named sync/async MRO message handlers; this is not
    # an ordinary OO override of the mixin hook.
    async def on_mount(self) -> None:  # type: ignore[override]
        self.query_one("#console-character-picker-query", Input).focus()
        await self._refresh_results("")

    def _clear_pending(self) -> None:
        """Un-stage the pick and hide the placement buttons.

        Qodo PR #1153: ``_pending`` survived a query change or cursor move
        while the Swap/New buttons stayed on screen, so a click could
        apply a character the user was no longer looking at.
        """
        if self._pending is None:
            return
        self._pending = None
        try:
            self.query_one(
                "#console-character-picker-placement", Horizontal
            ).display = False
            self.query_one("#console-character-picker-hint", Static).update(
                "Enter picks a character, then choose where it lands."
            )
            self.query_one("#console-character-picker-query", Input).focus()
        except Exception:
            pass

    def _update_description_preview(self) -> None:
        """Render a single-line description preview for the highlighted character."""
        try:
            preview = self.query_one("#console-character-picker-preview", Static)
        except Exception:
            return
        if not self._results or not (0 <= self._selected_index < len(self._results)):
            preview.update("")
            return
        option = self._results[self._selected_index]
        raw_desc = " ".join((option.description or "").split())
        if not raw_desc:
            preview.update("No description.")
            return
        preview.update(
            sanitize_character_display_label(
                raw_desc,
                max_characters=CHARACTER_PICKER_NAME_MAX_CHARACTERS,
            )
        )

    def _activate_row_index(self, index: int) -> None:
        """Highlight and stage the clicked result row."""
        if not (0 <= index < len(self._results)):
            return
        self._selected_index = index
        self._update_row_labels(scroll=False)
        self._select(self._results[index])

    async def _refresh_results(self, query: str) -> None:
        """Recompute and remount the result rows for ``query``."""
        self._clear_pending()
        self._results = filter_character_options(self._options, query)
        self._selected_index = 0
        results = self.query_one("#console-character-picker-results", VerticalScroll)
        await results.remove_children()
        if not self._results:
            await results.mount(
                Static(
                    "No characters match.",
                    id="console-character-picker-empty",
                    markup=False,
                )
            )
            self._update_description_preview()
            return
        rows = []
        for index, option in enumerate(self._results):
            marker = "> " if index == self._selected_index else "  "
            current = (
                "  (current)"
                if option.character_id == (self._current_character_id)
                else ""
            )
            display_name = sanitize_character_display_label(
                option.name,
                max_characters=CHARACTER_PICKER_NAME_MAX_CHARACTERS,
            )
            rows.append(
                _ClickableCharacterRow(
                    f"{marker}{display_name}{current}",
                    option_index=index,
                    id=f"console-character-picker-row-{option.character_id}",
                    classes="console-character-picker-result",
                    markup=False,
                )
            )
        await results.mount(*rows)
        self._update_description_preview()

    def _select(self, option: ConsoleCharacterOption) -> None:
        """Stage ``option`` and reveal the placement buttons."""
        self._pending = option
        placement = self.query_one("#console-character-picker-placement", Horizontal)
        placement.display = True
        display_name = sanitize_character_display_label(
            option.name,
            max_characters=CHARACTER_PICKER_NAME_MAX_CHARACTERS,
        )
        self.query_one("#console-character-picker-hint", Static).update(
            f"{display_name}: swap into this chat, or start a new one?"
        )
        self.query_one("#console-character-placement-swap", Button).focus()

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id != "console-character-picker-query":
            return
        event.stop()
        query = event.value
        self._cancel_query_debounce()
        self._query_debounce_timer = self.set_timer(
            SEARCH_DEBOUNCE_SECONDS,
            lambda: self.run_worker(
                self._refresh_results(query),
                exclusive=True,
                group="console-character-picker-search",
            ),
        )

    def _cancel_query_debounce(self) -> None:
        if self._query_debounce_timer is not None:
            self._query_debounce_timer.stop()
            self._query_debounce_timer = None

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id != "console-character-picker-query":
            return
        event.stop()
        if self._results:
            self._select(self._results[self._selected_index])

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if self._pending is None:
            return
        if event.button.id == "console-character-placement-swap":
            event.stop()
            self._finish("swap")
        elif event.button.id == "console-character-placement-new":
            event.stop()
            self._finish("new")

    def _finish(self, placement: CharacterPlacement) -> None:
        assert self._pending is not None
        self._cancel_query_debounce()
        self.dismiss(
            ConsoleCharacterChoice(
                character_id=self._pending.character_id,
                name=self._pending.name,
                placement=placement,
            )
        )

    async def action_cursor_down(self) -> None:
        self._clear_pending()
        if self._results:
            self._selected_index = (self._selected_index + 1) % len(self._results)
            await self._repaint_markers()

    async def action_cursor_up(self) -> None:
        self._clear_pending()
        if self._results:
            self._selected_index = (self._selected_index - 1) % len(self._results)
            await self._repaint_markers()

    def _update_row_labels(self, *, scroll: bool = True) -> None:
        highlighted_row: Static | None = None
        for index, option in enumerate(self._results):
            marker = "> " if index == self._selected_index else "  "
            current = (
                "  (current)"
                if option.character_id == (self._current_character_id)
                else ""
            )
            display_name = sanitize_character_display_label(
                option.name,
                max_characters=CHARACTER_PICKER_NAME_MAX_CHARACTERS,
            )
            try:
                row = self.query_one(
                    f"#console-character-picker-row-{option.character_id}", Static
                )
            except Exception:
                continue
            row.update(f"{marker}{display_name}{current}")
            if index == self._selected_index:
                highlighted_row = row
        if scroll and highlighted_row is not None:
            highlighted_row.scroll_visible(animate=False)
        self._update_description_preview()

    async def _repaint_markers(self) -> None:
        self._update_row_labels(scroll=True)

    async def action_dismiss_picker(self) -> None:
        await self.request_safe_cancel(source="visible")

    async def _perform_safe_cancel(self, *, source: str) -> None:
        del source

        async def cancel_debounce() -> None:
            self._cancel_query_debounce()

        await self.run_cancel_effect_once(cancel_debounce)
        self.dismiss_safe_once(None)
