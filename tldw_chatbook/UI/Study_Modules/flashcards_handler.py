"""Screen-local flashcards controller for the Study window."""

from __future__ import annotations

import asyncio
import functools
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Optional

from loguru import logger
from rich.text import Text
from textual.css.query import NoMatches, QueryError
from textual.widget import MountError
from textual.widgets import (
    Button,
    Input,
    Label,
    ListItem,
    ListView,
    Select,
    Static,
    TextArea,
)

from ...Study_Interop import LocalStudyService, ServerStudyService, StudyScopeService
from ..Screens.study_scope_models import StudyScopeType

if TYPE_CHECKING:
    from ..Study_Window import StudyWindow


FLASHCARD_SCOPE_UNAVAILABLE_TOOLTIP = "Workspace Flashcards require server mode. Switch to server mode or use Global Study to edit flashcards."
FLASHCARD_SELECT_DECK_TOOLTIP = (
    "Select or create a deck before adding cards or starting review."
)
FLASHCARD_SELECT_CARD_DELETE_TOOLTIP = "Select a flashcard before deleting it."
FLASHCARD_SELECT_CARD_MOVE_TOOLTIP = (
    "Select a flashcard and a different target deck before moving it."
)
FLASHCARD_SELECT_DECK_DELETE_TOOLTIP = "Select a deck before deleting it."
FLASHCARD_DELETE_DECK_SERVER_TOOLTIP = "Server mode does not support deck deletion. Delete cards individually or switch to local mode."


def _quiet_when_swapped_out(action):
    """End a controller action quietly when its sub-view is swapped out under it.

    The Study window stays mounted while its sub-view goes, so any lookup an
    action makes after an await (its service call, the card-list rebuild) can
    miss. It then has nothing left to show, and `NoMatches` out of its worker
    or button handler would end the app.

    Args:
        action: An async method of a controller that names its `SUB_VIEW`.

    Returns:
        The method, with its result, ending on a `NoMatches` raised once
        `SUB_VIEW` is no longer the sub-view, has been swapped out and back
        (the new panel is not composed yet) or the window is being removed (a
        tab switch); one raised while the same panel is shown is a bug and
        raises. It also ends on a `NoMatches` or `MountError` raised once the
        window has left the app -- above all while the app quits (TASK-34751):
        every widget reads as detached once `App._exit` is set, so a
        card-list rebuild resuming then raised `MountError` from its worker.
    """

    @functools.wraps(action)
    async def guarded(self, *args: Any, **kwargs: Any) -> Any:
        swaps = getattr(self.window, "view_swaps", 0)
        try:
            return await action(self, *args, **kwargs)
        except (NoMatches, MountError) as error:
            if not self.window.is_attached:
                return  # the app is quitting, or the window is gone
            if isinstance(error, MountError):
                raise
            # Ask the window, not the DOM: a removal goes leaf first, so
            # `#card-list` can outlive `#review-status` for a moment. A tab
            # switch removes the window and leaves `current_view` alone;
            # `display` is False once the window is being removed.
            if (
                self.window.current_view == self.SUB_VIEW
                and self.window.display
                and getattr(self.window, "view_swaps", 0) == swaps
            ):
                raise

    return guarded


class StudyFlashcardsController:
    """Own flashcards deck/card/review interactions inside the Study screen."""

    SUB_VIEW = "flashcards"

    def __init__(self, window: "StudyWindow"):
        self.window = window
        self.app_instance = window.app_instance
        self.current_review_card: Optional[dict[str, Any]] = None
        self.current_review_session_id: Optional[int] = None
        self.current_review_session_mode: Optional[str] = None
        self._pending_review_session_teardown: Optional[dict[str, Any]] = None
        self.current_decks: list[dict[str, Any]] = []
        self.current_cards: list[dict[str, Any]] = []
        self.selected_deck_record: Optional[dict[str, Any]] = None
        self.selected_card_record: Optional[dict[str, Any]] = None
        self._scope_service_cache: Optional[StudyScopeService] = None
        self.has_decks: bool = False
        # TASK-19559: rating submissions are serialised, never cancelled --
        # see `submit_rating`.
        self._review_submit_lock = asyncio.Lock()
        # One `#card-list` rebuild at a time: six paths await
        # `refresh_cards()` outside the exclusive `study-refresh-cards` worker
        # group, and `create_deck` also triggers that group's rebuild.
        self._refresh_cards_lock = asyncio.Lock()
        self._create_card_lock = asyncio.Lock()
        # TASK-19559 review: a monotonic token for "which card is on screen
        # right now". It is bumped every time the presented card changes and
        # every time the panel is torn down, so a rating that finishes saving
        # can tell whether the panel it was started from is still the one in
        # front of the user. See `submit_rating`.
        self._review_presentation: int = 0
        # The presentation a review has already been written for. SM-2 is
        # compounding, so a second submission for the SAME presentation is a
        # double-submit, not a second review -- see `submit_rating`.
        self._reviewed_presentation: Optional[int] = None

    def _current_mode(self) -> str:
        getter = getattr(self.app_instance, "get_authoritative_runtime_source", None)
        if callable(getter):
            normalized = str(getter() or "").strip().lower()
            if normalized in {"local", "server"}:
                return normalized
        candidates = (
            getattr(self.window, "runtime_backend", None),
            getattr(self.app_instance, "runtime_backend", None),
            getattr(self.app_instance, "current_runtime_backend", None),
        )
        for candidate in candidates:
            normalized = str(candidate or "").strip().lower()
            if normalized in {"local", "server"}:
                return normalized
        return "local"

    def _notify(self, message: str, severity: str = "warning") -> None:
        notifier = getattr(self.window, "notify", None)
        if callable(notifier):
            notifier(message, severity=severity)
            return
        notifier = getattr(self.app_instance, "notify", None)
        if callable(notifier):
            notifier(message, severity=severity)

    def _scope_state(self) -> Any:
        scope_state = getattr(self.window, "current_scope_state", None)
        if scope_state is not None:
            return scope_state
        screen = getattr(self.window, "screen", None)
        return getattr(screen, "current_scope", None)

    @staticmethod
    def _scope_type_value(scope_state: Any) -> str:
        scope_type = getattr(scope_state, "scope_type", None)
        scope_value = getattr(scope_type, "value", scope_type)
        return str(scope_value or "global").strip().lower()

    def _scope_type(self) -> str:
        return self._scope_type_value(self._scope_state())

    def _workspace_id(self) -> Optional[str]:
        scope_state = self._scope_state()
        if self._scope_type_value(scope_state) != StudyScopeType.WORKSPACE.value:
            return None
        workspace_id = getattr(scope_state, "workspace_id", None)
        return str(workspace_id or "").strip() or None

    def _scope_is_available(self) -> bool:
        scope_state = self._scope_state()
        if scope_state is None:
            return True
        if self._scope_type_value(scope_state) != StudyScopeType.WORKSPACE.value:
            return True
        return bool(
            getattr(scope_state, "workspace_scope_available", False)
        ) and not bool(str(getattr(scope_state, "error_message", "") or "").strip())

    def _scope_unavailable_message(self) -> str:
        scope_state = self._scope_state()
        message = str(getattr(scope_state, "error_message", "") or "").strip()
        if message:
            return message
        if self._scope_type() == StudyScopeType.WORKSPACE.value:
            backend = str(getattr(scope_state, "backend", "") or "unknown")
            return f"Workspace study is unavailable on {backend}."
        return "Study flashcards backend is unavailable."

    def _scope_empty_message(self) -> str:
        if self._scope_type() == StudyScopeType.WORKSPACE.value:
            return (
                "No study decks in this workspace yet. Create a workspace deck, "
                "or switch to Global Study to review existing decks."
            )
        return (
            "No study decks yet. Create a deck, add flashcards, then start reviewing."
        )

    def _scope_arguments(self) -> dict[str, Any]:
        scope_type = self._scope_type()
        return {
            "scope_type": scope_type,
            "workspace_id": (
                self._workspace_id()
                if scope_type == StudyScopeType.WORKSPACE.value
                else None
            ),
        }

    def _workspace_create_arguments(self) -> dict[str, Any]:
        if self._current_mode() != "server":
            return {"scope_type": self._scope_type(), "workspace_id": None}
        return self._scope_arguments()

    def _policy_action_allowed(self, action_id: str) -> bool:
        checker = getattr(self.app_instance, "require_ui_action_allowed", None)
        if not callable(checker):
            return True
        decision = checker(
            action_id=action_id,
            scope_type=self._scope_type(),
        )
        return bool(getattr(decision, "allowed", False))

    def _review_session_mode(self) -> str:
        stored_mode = str(self.current_review_session_mode or "").strip().lower()
        if stored_mode in {"local", "server"}:
            return stored_mode

        current_card = self.current_review_card or {}
        backend = str(current_card.get("backend") or "").strip().lower()
        if backend in {"local", "server"}:
            return backend

        if self.current_review_session_id is not None:
            if self._current_mode() == "server":
                return "server"

            record_id = str(current_card.get("record_id") or "").strip()
            if ":" in record_id:
                prefix = record_id.split(":", 1)[0].strip().lower()
                if prefix in {"local", "server"}:
                    return prefix

            # Local review responses do not currently create durable review session ids.
            return "server"

        record_id = str(current_card.get("record_id") or "").strip()
        if ":" in record_id:
            prefix = record_id.split(":", 1)[0].strip().lower()
            if prefix in {"local", "server"}:
                return prefix
        return self._current_mode()

    def _scope_service(self) -> Optional[StudyScopeService]:
        service = getattr(self.app_instance, "study_scope_service", None)
        if service is not None:
            return service
        if self._scope_service_cache is not None:
            return self._scope_service_cache

        local_service = None
        db = getattr(self.app_instance, "chachanotes_db", None)
        if db is not None:
            local_service = LocalStudyService(db=db)

        try:
            server_service = ServerStudyService.from_config(
                getattr(self.app_instance, "app_config", {}) or {}
            )
        except ValueError:
            server_service = ServerStudyService(client=None)

        if local_service is None and getattr(server_service, "client", None) is None:
            return None

        self._scope_service_cache = StudyScopeService(
            local_service=local_service,
            server_service=server_service,
        )
        return self._scope_service_cache

    def _review_session_teardown_request(self) -> Optional[dict[str, Any]]:
        if self._pending_review_session_teardown is not None:
            return dict(self._pending_review_session_teardown)
        if self.current_review_session_id is None:
            return None
        return {
            "mode": self._review_session_mode(),
            **self._scope_arguments(),
            "review_session_id": self.current_review_session_id,
        }

    @staticmethod
    def _is_blank_select_value(value: Any) -> bool:
        return value in {None, "", False, Select.BLANK} or str(value).startswith(
            "Select."
        )

    def _selected_deck_id(self) -> Optional[str]:
        try:
            deck_select = self.window.query_one("#deck-select", Select)
        except Exception:
            return None
        value = getattr(deck_select, "value", None)
        if self._is_blank_select_value(value):
            return None
        return str(value)

    def _selected_deck_record(self) -> Optional[dict[str, Any]]:
        deck_id = self._selected_deck_id()
        if deck_id is None:
            return None
        for deck in self.current_decks:
            if str(deck.get("backing_id") or "") == deck_id:
                return deck
        return None

    def _selected_target_deck_record(self) -> Optional[dict[str, Any]]:
        try:
            target_select = self.window.query_one("#move-card-target-select", Select)
        except Exception:
            return None
        value = getattr(target_select, "value", None)
        if self._is_blank_select_value(value):
            return None
        selected_deck_id = self._selected_deck_id()
        for deck in self.current_decks:
            backing_id = str(deck.get("backing_id") or "")
            if backing_id == str(value) and backing_id != selected_deck_id:
                return deck
        return None

    def _reconcile_live_selection_state(self) -> None:
        live_deck = self._selected_deck_record()
        self.selected_deck_record = live_deck

        if live_deck is None:
            self.selected_card_record = None
            return

        selected_card = self.selected_card_record
        if selected_card is None:
            return

        live_deck_record_id = str(live_deck.get("record_id") or "")
        selected_card_deck_record_id = str(selected_card.get("deck_record_id") or "")
        if selected_card_deck_record_id != live_deck_record_id:
            self.selected_card_record = None

    def handle_scope_changed(self) -> None:
        """Reset controller-local state before scoped study data reloads."""
        self.current_review_card = None
        self.current_review_session_id = None
        self.current_review_session_mode = None
        self.current_decks = []
        self.current_cards = []
        self.selected_deck_record = None
        self.selected_card_record = None
        self.has_decks = False
        try:
            deck_select = self.window.query_one("#deck-select", Select)
            deck_select.set_options([("No decks available", Select.BLANK)])
            deck_select.clear()
        except Exception:
            pass
        try:
            list_view = self.window.query_one("#card-list", ListView)
            list_view.remove_children()
        except Exception:
            pass
        self._sync_move_target_options()
        try:
            self.reset_review_panel(
                self._scope_unavailable_message()
                if not self._scope_is_available()
                else "Select a deck to review cards."
            )
        except Exception:
            pass
        self._update_lifecycle_controls()

    @staticmethod
    def _card_row_index_from_widget(widget: ListItem) -> Optional[int]:
        widget_id = str(widget.id or "")
        if not widget_id.startswith("flashcard-row-"):
            return None
        try:
            return int(widget_id.replace("flashcard-row-", "", 1))
        except ValueError:
            return None

    def _sync_move_target_options(self) -> None:
        try:
            target_select = self.window.query_one("#move-card-target-select", Select)
        except Exception:
            return

        selected_deck_id = self._selected_deck_id()
        options = [
            (Text(str(deck.get("name") or "Unnamed deck")), str(deck.get("backing_id")))
            for deck in self.current_decks
            if deck.get("backing_id") not in {None, "", selected_deck_id}
        ]
        if not options:
            target_select.set_options([("No target decks available", Select.BLANK)])
            target_select.clear()
            return

        target_select.set_options(options)
        valid_values = {option[1] for option in options}
        if str(getattr(target_select, "value", "")) not in {
            str(value) for value in valid_values
        }:
            target_select.clear()

    def _update_lifecycle_controls(self) -> None:
        self._reconcile_live_selection_state()
        try:
            create_deck_button = self.window.query_one("#create-deck-button", Button)
            create_card_button = self.window.query_one("#create-card-btn", Button)
            start_review_button = self.window.query_one("#start-review-btn", Button)
            move_selected_button = self.window.query_one(
                "#move-selected-card-button", Button
            )
            delete_selected_button = self.window.query_one(
                "#delete-selected-card-button", Button
            )
            delete_deck_button = self.window.query_one("#delete-deck-button", Button)
        except Exception:
            return

        scope_enabled = self._scope_is_available()
        selected_card = self.selected_card_record
        selected_target_deck = self._selected_target_deck_record()
        selected_deck = self.selected_deck_record

        create_deck_button.disabled = not scope_enabled
        create_card_button.disabled = not scope_enabled or selected_deck is None
        start_review_button.disabled = not scope_enabled or selected_deck is None

        if not scope_enabled:
            for button in (
                create_deck_button,
                create_card_button,
                start_review_button,
                delete_selected_button,
                move_selected_button,
                delete_deck_button,
            ):
                button.tooltip = FLASHCARD_SCOPE_UNAVAILABLE_TOOLTIP
            delete_selected_button.disabled = True
            move_selected_button.disabled = True
            delete_deck_button.disabled = True
            return

        delete_selected_button.disabled = selected_card is None
        move_selected_button.disabled = (
            selected_card is None or selected_target_deck is None
        )
        delete_deck_button.disabled = (
            self._current_mode() == "server" or selected_deck is None
        )
        create_deck_button.tooltip = None
        create_card_button.tooltip = (
            FLASHCARD_SELECT_DECK_TOOLTIP if selected_deck is None else None
        )
        start_review_button.tooltip = (
            FLASHCARD_SELECT_DECK_TOOLTIP if selected_deck is None else None
        )
        delete_selected_button.tooltip = (
            FLASHCARD_SELECT_CARD_DELETE_TOOLTIP if selected_card is None else None
        )
        move_selected_button.tooltip = (
            FLASHCARD_SELECT_CARD_MOVE_TOOLTIP
            if selected_card is None or selected_target_deck is None
            else None
        )
        if self._current_mode() == "server":
            delete_deck_button.tooltip = FLASHCARD_DELETE_DECK_SERVER_TOOLTIP
        else:
            delete_deck_button.tooltip = (
                FLASHCARD_SELECT_DECK_DELETE_TOOLTIP if selected_deck is None else None
            )

    def _parse_tags(self, text: str) -> list[str]:
        return [item for item in str(text or "").split() if item.strip()]

    def _set_review_status(self, message: str) -> None:
        self.window.query_one("#review-status", Static).update(message)

    def _set_review_card(
        self, *, front: str = "", back: str = "", show_back: bool = False
    ) -> None:
        front_widget = self.window.query_one("#review-front", Static)
        back_widget = self.window.query_one("#review-back", Static)
        front_widget.update(front)
        back_widget.update(back)
        back_widget.display = show_back

    def _set_next_intervals(self, intervals: Optional[dict[str, Any]]) -> None:
        widget = self.window.query_one("#review-next-intervals", Static)
        if not intervals:
            widget.update("")
            return
        summary = "  ".join(f"{key}: {value}" for key, value in intervals.items())
        widget.update(summary)

    def _capture_review_panel_state(self) -> dict[str, Any]:
        front_widget = self.window.query_one("#review-front", Static)
        back_widget = self.window.query_one("#review-back", Static)
        intervals_widget = self.window.query_one("#review-next-intervals", Static)
        show_answer_button = self.window.query_one("#show-answer-button", Button)
        rating_buttons = [
            self.window.query_one(f"#review-rating-{rating}", Button)
            for rating in range(6)
        ]
        return {
            "status": str(self.window.query_one("#review-status", Static).render()),
            "front": str(front_widget.render()),
            "back": str(back_widget.render()),
            "show_back": bool(back_widget.display),
            "intervals": str(intervals_widget.render()),
            "show_answer_enabled": not show_answer_button.disabled,
            "ratings_enabled": all(not button.disabled for button in rating_buttons),
        }

    def _restore_review_panel_state(self, state: dict[str, Any]) -> None:
        self._set_review_status(str(state.get("status") or ""))
        self._set_review_card(
            front=str(state.get("front") or ""),
            back=str(state.get("back") or ""),
            show_back=bool(state.get("show_back")),
        )
        intervals = str(state.get("intervals") or "")
        self.window.query_one("#review-next-intervals", Static).update(intervals)
        self._set_review_controls(
            show_answer_enabled=bool(state.get("show_answer_enabled")),
            ratings_enabled=bool(state.get("ratings_enabled")),
        )

    def _set_review_controls(
        self, *, show_answer_enabled: bool, ratings_enabled: bool
    ) -> None:
        show_answer = self.window.query_one("#show-answer-button", Button)
        show_answer.disabled = not show_answer_enabled
        for rating in range(6):
            button = self.window.query_one(f"#review-rating-{rating}", Button)
            button.disabled = not ratings_enabled

    def _bump_review_presentation(self) -> int:
        """Claim a new "card on screen" token.

        TASK-19559 review: called every time the presented card changes or the
        review panel is torn down. `submit_rating` captures the token before it
        awaits and re-checks it afterwards, which is the arrival-time guard the
        rest of this change already applies in `ccp_character_handler`,
        `model_installed_view` and the Settings backup load.
        """
        self._review_presentation += 1
        return self._review_presentation

    def _review_panel_is_live(self) -> bool:
        """Is the review panel still mounted?

        `StudyWindow.watch_current_view` calls `remove_children()` on the view
        container, so switching sub-view destroys these widgets outright while
        a rating save is still in flight. Every `_set_review_*` helper does a
        bare `query_one`, so touching them afterwards raises `NoMatches` out of
        the worker.
        """
        try:
            self.window.query_one("#review-status", Static)
        except (NoMatches, QueryError):
            return False
        return True

    def reset_review_panel(self, message: str) -> None:
        self._bump_review_presentation()
        self.current_review_card = None
        self.current_review_session_id = None
        self.current_review_session_mode = None
        self._set_review_status(message)
        self._set_review_card(front="", back="", show_back=False)
        self._set_next_intervals(None)
        self._set_review_controls(show_answer_enabled=False, ratings_enabled=False)

    async def _wait_for_flashcards_widgets(self) -> bool:
        for _ in range(25):
            try:
                deck_select = self.window.query_one("#deck-select", Select)
            except Exception:
                await asyncio.sleep(0.01)
                continue

            if getattr(deck_select, "is_mounted", False) and list(deck_select.children):
                return True
            await asyncio.sleep(0.01)
        return False

    @_quiet_when_swapped_out
    async def initialize_view(
        self,
        *,
        research_owner_id: str = "",
        research_current: Callable[[], bool] | None = None,
    ) -> bool | None:
        service = self._scope_service()
        if service is None:
            self.reset_review_panel("Study flashcards backend is unavailable.")
            return False
        if not await self._wait_for_flashcards_widgets():
            logger.warning(
                "Study flashcards UI did not finish mounting before initialization"
            )
            self.reset_review_panel("Study flashcards UI is still loading.")
            return False
        if not self._scope_is_available():
            self.handle_scope_changed()
            return False
        await self.refresh_decks(
            preferred_selection=research_owner_id or None,
            exact_selection=bool(research_owner_id),
            research_current=research_current,
        )
        if research_current is not None and not research_current():
            return False
        # Before the cards load: the user may pick another deck meanwhile.
        opened = bool(
            research_owner_id and self._selected_deck_id() == research_owner_id
        )
        await self.refresh_cards()
        if not self.window.query("#deck-select"):
            return None  # the panel closed meanwhile
        return opened

    async def refresh_decks(
        self,
        *,
        preserve_selection: bool = True,
        preferred_selection: Optional[str] = None,
        exact_selection: bool = False,
        research_current: Callable[[], bool] | None = None,
    ) -> None:
        service = self._scope_service()
        if service is None:
            self.reset_review_panel("Study flashcards backend is unavailable.")
            return
        if not self._scope_is_available():
            self.handle_scope_changed()
            return

        selected_before = self._selected_deck_id() if preserve_selection else None
        mode = self._current_mode()
        try:
            decks = await service.list_decks(mode=mode, **self._scope_arguments())
            requested = preferred_selection if exact_selection else selected_before
            if research_current is not None and not research_current():
                return
            lookup = getattr(service, "get_local_deck", None)
            if (
                requested
                and mode == "server"
                and exact_selection
                and not any(str(record.get("backing_id")) == requested for record in decks)
            ):
                target = await service.get_workspace_deck(
                    deck_id=requested, workspace_id=self._workspace_id()
                )
                if target:
                    decks = [*decks, target]
            if (
                requested
                and mode == "local"
                and callable(lookup)
                and not any(str(deck.get("backing_id")) == requested for deck in decks)
            ):
                target = await lookup(requested)
                if target and str(target.get("backing_id")) == requested:
                    decks = [*decks, target]
        except ValueError:
            self.handle_scope_changed()
            return
        if exact_selection and (
            mode != self._current_mode()
            or (research_current is not None and not research_current())
        ):
            return
        self.current_decks = list(decks)

        deck_select = self.window.query_one("#deck-select", Select)
        # Text: a str prompt is markup ("[new]" vanishes, "[/]" raises).
        options = [
            (Text(str(deck.get("name") or "Unnamed deck")), str(deck.get("backing_id")))
            for deck in decks
            if deck.get("backing_id") not in {None, ""}
        ]
        self.has_decks = bool(options)
        if not options:
            options = [("No decks available", Select.BLANK)]
        deck_select.set_options(options)

        available_values = {option[1] for option in options}
        if preferred_selection in available_values:
            deck_select.value = str(preferred_selection)
        elif not exact_selection and selected_before in available_values:
            deck_select.value = selected_before
        else:
            deck_select.clear()

        self.selected_deck_record = self._selected_deck_record()
        self._sync_move_target_options()

        if options == [("No decks available", Select.BLANK)]:
            self.selected_deck_record = None
            self.selected_card_record = None
            self.reset_review_panel(self._scope_empty_message())
        elif self._selected_deck_id() is None:
            self.selected_card_record = None
            self.reset_review_panel("Select a deck to review cards.")

        self._update_lifecycle_controls()

    @_quiet_when_swapped_out
    async def refresh_cards(self, *, preserve_review_panel: bool = False) -> None:
        """Rebuild `#card-list`; concurrent rebuilds run one after another.

        Interleaved, one rebuild's clear landed between the other's clear and
        appends, so the list held both rebuilds' rows.
        """
        async with self._refresh_cards_lock:
            await self._rebuild_card_list(preserve_review_panel=preserve_review_panel)

    async def _rebuild_card_list(self, *, preserve_review_panel: bool) -> None:
        service = self._scope_service()
        if service is None:
            self.reset_review_panel("Study flashcards backend is unavailable.")
            return
        if not self._scope_is_available():
            self.handle_scope_changed()
            return

        # `refresh_cards` ends quietly on a lookup that misses; the search box
        # is read before the next await.
        list_view = self.window.query_one("#card-list", ListView)
        search_value = self.window.query_one("#flashcard-search-input", Input).value
        await list_view.clear()
        self.current_cards = []
        self.selected_card_record = None

        deck_id = self._selected_deck_id()
        self.selected_deck_record = self._selected_deck_record()
        self._sync_move_target_options()
        if deck_id is None:
            if not self.has_decks:
                self.reset_review_panel(self._scope_empty_message())
            else:
                self.reset_review_panel("Select a deck to review cards.")
            self._update_lifecycle_controls()
            return

        # TASK-34000.6 (S-05): no scope keywords here. A card list is scoped by
        # its deck on both backends (`LocalStudyService.list_flashcards(deck_id=
        # ...)`, `ServerStudyService.list_flashcards(deck_id=...)`), and the deck
        # came from the scope-filtered `list_decks` above; `StudyScopeService.
        # list_flashcards` has no `scope_type`/`workspace_id` and spreading
        # `_scope_arguments()` into it raised TypeError the moment a deck was
        # selected -- an unhandled exception that exited the app.
        cards = await service.list_flashcards(
            mode=self._current_mode(),
            deck_id=deck_id,
            q=search_value,
            limit=100,
            offset=0,
        )
        self.current_cards = list(cards)

        if not cards:
            empty_item = ListItem(Label("No cards in this deck."))
            empty_item.study_card_record = None
            await list_view.append(empty_item)
            if not preserve_review_panel:
                self.reset_review_panel("No cards due for review.")
            self._update_lifecycle_controls()
            return

        for index, card in enumerate(cards):
            queue_state = str(card.get("queue_state") or "unknown")
            label = f"{card.get('front', '')} [{queue_state}]"
            # Literal: as markup "[new]" is a style tag and "[/]" raises.
            list_item = ListItem(Label(label, markup=False))
            list_item.study_card_record = card
            list_item.study_card_index = index
            await list_view.append(list_item)

        if not preserve_review_panel:
            self._set_review_status("Ready to review selected deck.")
        self._update_lifecycle_controls()

    @_quiet_when_swapped_out
    async def create_deck(self) -> None:
        service = self._scope_service()
        if service is None:
            self._notify("Study flashcards backend is unavailable.")
            return
        if not self._scope_is_available():
            self.handle_scope_changed()
            return

        name_input = self.window.query_one("#new-deck-name-input", Input)
        submitted_name = name_input.value
        name = str(submitted_name or "").strip()
        if not name:
            self._notify("Deck name is required.")
            return

        if not self._policy_action_allowed(f"study.deck.create.{self._current_mode()}"):
            return
        try:
            created = await service.create_deck(
                mode=self._current_mode(),
                name=name,
                description=None,
                scheduler_type=None,
                **self._workspace_create_arguments(),
            )
        except Exception:
            logger.opt(exception=True).error("Failed to create study deck")
            self._notify("Failed to create deck.", severity="error")
            return

        if name_input.value == submitted_name:
            name_input.value = ""
        created_deck_id = str(
            created.get("backing_id") or created.get("record_id") or Select.BLANK
        )
        await self.refresh_decks(
            preserve_selection=False,
            preferred_selection=created_deck_id,
        )
        await self.refresh_cards()
        self._set_review_status(f"Deck '{created.get('name', name)}' created.")

    @_quiet_when_swapped_out
    async def create_card(self) -> None:
        """Save the card in the form and list it; refuse a press until then.

        TASK-56601: a second press used to cancel the first one after its save,
        inside the list rebuild, then stop at the emptied form: the list stayed
        blank. It does not queue either: the form changes when the first one ends.
        """
        if self._create_card_lock.locked():
            self._notify("Still adding the last card. Try again in a moment.")
            return
        async with self._create_card_lock:
            await self._create_card()

    async def _create_card(self) -> None:
        service = self._scope_service()
        if service is None:
            self._notify("Study flashcards backend is unavailable.")
            return
        if not self._scope_is_available():
            self.handle_scope_changed()
            return

        deck_id = self._selected_deck_id()
        if deck_id is None:
            self._notify("Select a deck before creating a card.")
            return

        front_widget = self.window.query_one("#card-front", TextArea)
        back_widget = self.window.query_one("#card-back", TextArea)
        tags_widget = self.window.query_one("#card-tags", Input)
        submitted_front = front_widget.text
        submitted_back = back_widget.text
        submitted_tags = tags_widget.value
        front = str(submitted_front or "").strip()
        back = str(submitted_back or "").strip()
        if not front:
            self._notify("Card front is required.")
            return
        if not back:
            self._notify("Card back is required.")
            return

        tags = self._parse_tags(submitted_tags)
        try:
            # TASK-34000.6: same contract as `refresh_cards` -- the card is
            # scoped by its deck; `StudyScopeService.create_flashcard` accepts
            # no scope keywords.
            await service.create_flashcard(
                mode=self._current_mode(),
                deck_id=deck_id,
                front=front,
                back=back,
                tags=tags,
                notes=None,
                extra=None,
            )
        except Exception:
            logger.opt(exception=True).error("Failed to create study flashcard")
            self._notify("Failed to create flashcard.", severity="error")
            return

        if front_widget.text == submitted_front:
            front_widget.text = ""
        if back_widget.text == submitted_back:
            back_widget.text = ""
        if tags_widget.value == submitted_tags:
            tags_widget.value = ""
        await self.refresh_cards()
        self._set_review_status("Flashcard created.")

    async def handle_deck_changed(self) -> None:
        await self.end_review_session_if_needed()
        await self.refresh_cards()

    async def handle_card_selected(self, event: Any) -> None:
        item = getattr(event, "item", None)
        if item is None:
            self.selected_card_record = None
            self._update_lifecycle_controls()
            return

        selected_record = getattr(item, "study_card_record", None)
        if not isinstance(selected_record, dict):
            row_index = self._card_row_index_from_widget(item)
            if row_index is None or row_index >= len(self.current_cards):
                self.selected_card_record = None
                self._update_lifecycle_controls()
                return
            selected_record = self.current_cards[row_index]

        self.selected_card_record = selected_record
        self._update_lifecycle_controls()

    def handle_move_target_changed(self) -> None:
        # No option rebuild here: `set_options` resets the selection, so the
        # pick would be undone. The deck list and deck changes rebuild them.
        self._update_lifecycle_controls()

    @_quiet_when_swapped_out
    async def delete_selected_card(
        self, *, expected_card_id: Optional[str] = None
    ) -> None:
        service = self._scope_service()
        self._reconcile_live_selection_state()
        selected_card = self.selected_card_record
        if service is None or selected_card is None or not self._scope_is_available():
            return
        card_id = str(selected_card.get("backing_id") or "")
        if expected_card_id is not None and card_id != expected_card_id:
            self._notify("Selected flashcard changed; deletion cancelled.")
            return

        try:
            await service.delete_flashcard(
                mode=self._current_mode(),
                card_id=card_id,
                expected_version=selected_card.get("version"),
                hard_delete=False,
            )
        except Exception:
            logger.opt(exception=True).error("Failed to delete study flashcard")
            self._notify("Failed to delete flashcard.", severity="error")
            return

        review_snapshot = None
        if self.current_review_card and str(
            self.current_review_card.get("backing_id") or ""
        ) == str(selected_card.get("backing_id") or ""):
            await self.end_review_session_if_needed()
            self.reset_review_panel("Selected flashcard deleted.")
            preserve_review_panel = False
        else:
            preserve_review_panel = True
            review_snapshot = self._capture_review_panel_state()
        self.selected_card_record = None
        await self.refresh_cards(preserve_review_panel=preserve_review_panel)
        if review_snapshot is not None:
            self._restore_review_panel_state(review_snapshot)

    @_quiet_when_swapped_out
    async def move_selected_card(self) -> None:
        service = self._scope_service()
        self._reconcile_live_selection_state()
        selected_card = self.selected_card_record
        target_deck = self._selected_target_deck_record()
        if (
            service is None
            or selected_card is None
            or target_deck is None
            or not self._scope_is_available()
        ):
            return

        try:
            await service.move_flashcard(
                mode=self._current_mode(),
                card_id=str(selected_card.get("backing_id") or ""),
                target_deck_id=str(target_deck.get("backing_id") or ""),
                expected_version=selected_card.get("version"),
            )
        except Exception:
            logger.opt(exception=True).error("Failed to move study flashcard")
            self._notify("Failed to move flashcard.", severity="error")
            return

        review_snapshot = None
        if self.current_review_card and str(
            self.current_review_card.get("backing_id") or ""
        ) == str(selected_card.get("backing_id") or ""):
            await self.end_review_session_if_needed()
            self.reset_review_panel("Selected flashcard moved.")
            preserve_review_panel = False
        else:
            preserve_review_panel = True
            review_snapshot = self._capture_review_panel_state()
        self.selected_card_record = None
        await self.refresh_cards(preserve_review_panel=preserve_review_panel)
        if review_snapshot is not None:
            self._restore_review_panel_state(review_snapshot)

    @_quiet_when_swapped_out
    async def delete_selected_deck(
        self, *, expected_deck_id: Optional[str] = None
    ) -> None:
        service = self._scope_service()
        self._reconcile_live_selection_state()
        selected_deck = self.selected_deck_record
        if service is None or selected_deck is None or not self._scope_is_available():
            return
        if self._current_mode() == "server":
            return
        deck_id = str(selected_deck.get("backing_id") or "")
        if expected_deck_id is not None and deck_id != expected_deck_id:
            self._notify("Selected deck changed; deletion cancelled.")
            return

        try:
            await service.delete_deck(
                mode=self._current_mode(),
                deck_id=deck_id,
                expected_version=selected_deck.get("version"),
                hard_delete=False,
            )
        except Exception:
            logger.opt(exception=True).error("Failed to delete study deck")
            self._notify("Failed to delete deck.", severity="error")
            return

        if self.current_review_card:
            await self.end_review_session_if_needed()
        self.selected_deck_record = None
        self.selected_card_record = None
        await self.refresh_decks(preserve_selection=False)
        await self.refresh_cards()
        message = (
            "Select a deck to review cards."
            if self.has_decks
            else self._scope_empty_message()
        )
        self.reset_review_panel(message)

    def confirm_delete_selected_card_target(self) -> Optional[tuple[str, str]]:
        """Validate card deletion pre-conditions and return ``(card_id, label)``."""
        service = self._scope_service()
        if service is None:
            self._notify("Study flashcards backend is unavailable.")
            return None
        if not self._scope_is_available():
            self._notify(self._scope_unavailable_message())
            return None
        self._reconcile_live_selection_state()
        selected_card = self.selected_card_record
        if selected_card is None:
            self._notify(FLASHCARD_SELECT_CARD_DELETE_TOOLTIP)
            return None
        card_id = str(selected_card.get("backing_id") or "")
        if not card_id:
            self._notify("Selected flashcard is missing an identifier.")
            return None
        front = str(selected_card.get("front") or "").strip()
        if len(front) > 80:
            front = f"{front[:77]}..."
        return card_id, front or "this flashcard"

    def confirm_delete_selected_deck_target(self) -> Optional[tuple[str, str]]:
        """Validate deck deletion pre-conditions and return ``(deck_id, name)``."""
        service = self._scope_service()
        if service is None:
            self._notify("Study flashcards backend is unavailable.")
            return None
        if not self._scope_is_available():
            self._notify(self._scope_unavailable_message())
            return None
        if self._current_mode() == "server":
            self._notify(FLASHCARD_DELETE_DECK_SERVER_TOOLTIP)
            return None
        self._reconcile_live_selection_state()
        selected_deck = self.selected_deck_record
        if selected_deck is None:
            self._notify(FLASHCARD_SELECT_DECK_DELETE_TOOLTIP)
            return None
        deck_id = str(selected_deck.get("backing_id") or "")
        if not deck_id:
            self._notify("Selected deck is missing an identifier.")
            return None
        name = str(selected_deck.get("name") or "").strip()
        return deck_id, name or "this deck"

    def can_reveal_answer(self) -> bool:
        """Return True when an active review card's answer can be revealed."""
        if not self.current_review_card or not self._review_panel_is_live():
            return False
        try:
            show_button = self.window.query_one("#show-answer-button", Button)
            back_widget = self.window.query_one("#review-back", Static)
        except NoMatches:
            return False
        return not show_button.disabled and not back_widget.display

    def can_submit_rating(self) -> bool:
        """Return True when the active review card's answer is revealed and ratable."""
        if not self.current_review_card or not self._review_panel_is_live():
            return False
        try:
            back_widget = self.window.query_one("#review-back", Static)
            rating_button = self.window.query_one("#review-rating-0", Button)
        except NoMatches:
            return False
        return bool(back_widget.display) and not rating_button.disabled

    def _record_flashcards_study_session(self) -> None:
        screen = getattr(self.window, "screen", None)
        start_session = getattr(screen, "start_study_session", None)
        if not callable(start_session):
            return
        deck_record = self._selected_deck_record()
        deck_name = (
            str((deck_record or {}).get("name") or "").strip() or "Flashcards review"
        )
        start_session(deck_name, section="flashcards")

    async def start_review(self) -> None:
        if not self._scope_is_available():
            return
        if self._pending_review_session_teardown is not None:
            await self.end_review_session_if_needed()
            if self._pending_review_session_teardown is not None:
                self._notify(
                    "Failed to close the previous review session.", severity="error"
                )
                return
        deck_id = self._selected_deck_id()
        if deck_id is None:
            self._notify("Select a deck before starting review.")
            return
        await self._load_next_review_candidate(deck_id=deck_id)
        if self.current_review_card is not None:
            self._record_flashcards_study_session()

    def show_answer(self) -> None:
        if not self.current_review_card:
            return
        self._set_review_card(
            front=str(self.current_review_card.get("front") or ""),
            back=str(self.current_review_card.get("back") or ""),
            show_back=True,
        )
        self._set_review_controls(show_answer_enabled=False, ratings_enabled=True)

    async def submit_rating(self, rating: int) -> None:
        """Write exactly one review for the card currently on screen.

        TASK-19559: a spaced-repetition rating is a durable write, so it must
        not be raced away by the next press -- exclusivity used to cancel the
        in-flight save, and `CancelledError` is a `BaseException` that the
        `except Exception` below cannot even observe. Three rules replace it:

        * **Serialised, never cancelled.** The lock queues a second press
          behind the first instead of destroying it.
        * **Once per presentation.** `update_flashcard_review` runs SM-2, which
          is *compounding and non-idempotent*: applying two reviews to one card
          moves it from `repetitions=1, interval=1d` to `repetitions=2,
          interval=6d`. Two rapid presses on the same card are a double-submit,
          not two recall events, so the second is dropped rather than
          compounded. (Ratings are also disabled the moment a press is
          accepted, so the UI cannot produce the second press at all; this
          check is the durable backstop for any programmatic caller.)
        * **Guarded at arrival.** `StudyWindow.watch_current_view` calls
          `remove_children()`, so leaving the flashcards sub-view mid-save
          destroys the widgets every `_set_review_*` helper queries, and the
          tail below would otherwise resurrect a review session that teardown
          had just ended. The presentation token is re-checked after the await.

        Qodo review of PR #1951 caught the corollary of rule two: the marker
        used to be claimed *before* the await, and the `CancelledError` branch
        re-raised without giving it back, so a cancelled save froze the panel
        for good -- buttons disabled, presentation marked reviewed, nothing
        written. The marker is now claimed only once the write has *returned*,
        which costs nothing: the lock is held across the await, so a queued
        second submission cannot reach the check until the first has either
        recorded its marker or failed. Cancellation therefore needs no rollback
        at all -- it only has to hand the buttons back (see below).
        """
        service = self._scope_service()
        card = self.current_review_card
        if service is None or not card or not self._scope_is_available():
            return

        # Captured synchronously, before the first await, so a queued second
        # press is judged against the card the user was actually looking at.
        presentation = self._review_presentation

        card_id = str(card.get("backing_id") or "")
        mode = self._current_mode()
        deck_id = self._selected_deck_id()
        # Qodo review of PR #1951: an error line with no context cannot be
        # correlated with anything. Ids and enum-ish values ONLY -- never the
        # card's `front`/`back`, which are the user's own study material, and
        # never a path (TASK-19864 is open on diagnostics that interpolate user
        # content into log text). `card_id`/`deck_id` are generated UUIDs
        # (`CharactersRAGDB._generate_uuid`), not anything the user typed.
        # The bound fields are the structured record; the same two ids are also
        # spelled into the message text below, because the shipped loguru sink
        # format (`Logging_Config.py`) renders `{message}` and not `{extra}`.
        log = logger.bind(
            operation="study.flashcard.submit_review",
            card_id=card_id,
            deck_id=deck_id,
            mode=mode,
            rating=rating,
            scope_type=self._scope_type(),
            presentation=presentation,
        )
        log_subject = f"card_id={card_id!r} deck_id={deck_id!r} mode={mode}"

        async with self._review_submit_lock:
            if self._reviewed_presentation == presentation:
                log.info(
                    "Ignoring a duplicate flashcard rating: this card has "
                    "already been reviewed once and SM-2 would compound it "
                    f"({log_subject})."
                )
                return

            # Stop the UI producing a second press for this same card.
            if self._review_panel_is_live():
                self._set_review_controls(
                    show_answer_enabled=False, ratings_enabled=False
                )

            try:
                outcome = await service.submit_flashcard_review(
                    mode=mode,
                    **self._scope_arguments(),
                    card_id=card_id,
                    rating=rating,
                    current_card=card,
                )
            except asyncio.CancelledError:
                # `CancelledError` is a `BaseException`, so the `except
                # Exception` below can never see it. Log it explicitly rather
                # than letting a lost review vanish silently, then re-raise so
                # the worker still unwinds (TASK-19559).
                #
                # The write's fate here is only knowable for the local backend:
                # `StudyScopeService.submit_flashcard_review` reaches
                # `LocalStudyService` through `_maybe_await`, which never
                # suspends for a synchronous result, so a cancellation cannot
                # be delivered between the SM-2 write and the return -- it must
                # have arrived before the call. The server backend awaits a
                # real HTTP round-trip, and a cancellation there can lose a
                # response for a review the server has already applied.
                #
                # We do not branch on the backend for that (the reasoning
                # depends on a collaborator's internal await structure, which
                # is not ours to pin). We err instead toward *retryable*: the
                # marker is not claimed, so the user can rate the card again.
                # The cost of erring this way is one possible re-application of
                # SM-2 in server mode; the cost of erring the other way is a
                # frozen panel holding a review that was never written and can
                # never be written. The retry is also made an informed one --
                # the status line and a toast say the save may not have landed
                # rather than letting the panel look untouched.
                log.warning(
                    "Flashcard review submission was cancelled before it "
                    "completed; the rating may not have been saved "
                    f"({log_subject})."
                )
                try:
                    if self._review_panel_is_live():
                        self._set_review_status(
                            "Review save was interrupted -- it may not have "
                            "been saved. Rate the card again to be sure."
                        )
                        self._set_review_controls(
                            show_answer_enabled=False, ratings_enabled=True
                        )
                        self._notify("Review save was interrupted.", severity="warning")
                except Exception:
                    # A cancellation usually means the app is going away, and
                    # nothing here may replace the CancelledError on its way
                    # out -- swallowing it would leave the worker looking like
                    # it finished normally.
                    log.opt(exception=True).warning(
                        "Could not restore the review panel after a cancelled "
                        f"rating ({log_subject})"
                    )
                raise
            except Exception:
                log.opt(exception=True).error(
                    f"Failed to submit flashcard review ({log_subject})"
                )
                self._notify("Failed to save review.", severity="error")
                # The write did not land, so the marker below was never
                # claimed and this presentation is still reviewable -- the user
                # just needs the buttons back to retry.
                if self._review_panel_is_live():
                    self._set_review_controls(
                        show_answer_enabled=False, ratings_enabled=True
                    )
                return

            # The write has returned, so SM-2 has been applied exactly once for
            # this presentation. Claim the marker BEFORE the arrival guard
            # below can return early, or a panel that moved on mid-save would
            # leave the presentation submittable a second time.
            self._reviewed_presentation = presentation

            # ARRIVAL GUARD. The write has landed; everything below only
            # touches UI and session state, and both are wrong to touch if the
            # panel this rating came from is gone or has already moved on.
            if (
                presentation != self._review_presentation
                or not self._review_panel_is_live()
            ):
                log.info(
                    "Flashcard review saved, but the review panel moved on "
                    "before the result arrived; leaving the current view alone."
                )
                return

            review_session = outcome.get("review_session") or {}
            session_id = review_session.get("review_session_id")
            if session_id is not None:
                self.current_review_session_id = int(session_id)
                self.current_review_session_mode = self._current_mode()

            self._set_review_status("Review saved.")
            self._set_next_intervals(outcome.get("next_intervals"))
            await self._load_next_review_candidate(deck_id=self._selected_deck_id())

    @_quiet_when_swapped_out  # Start review and a rating both await the next card
    async def _load_next_review_candidate(self, *, deck_id: Optional[str]) -> None:
        service = self._scope_service()
        if service is None or deck_id is None or not self._scope_is_available():
            self.reset_review_panel(
                self._scope_empty_message()
                if deck_id is None and not self.has_decks
                else "Select a deck to review cards."
            )
            return

        try:
            candidate = await service.get_next_review_candidate(
                mode=self._current_mode(),
                **self._scope_arguments(),
                deck_id=deck_id,
            )
        except Exception:
            logger.opt(exception=True).error("Failed to fetch next review candidate")
            self._notify("Failed to load review card.", severity="error")
            return

        card = candidate.get("card")
        if not card:
            await self.end_review_session_if_needed()
            self.reset_review_panel(
                self._scope_empty_message()
                if not self.has_decks
                else "No cards due for review."
            )
            return

        self._bump_review_presentation()
        self.current_review_card = card
        review_session = candidate.get("review_session") or {}
        session_id = review_session.get("review_session_id")
        if session_id is not None:
            self.current_review_session_id = int(session_id)
            self.current_review_session_mode = self._current_mode()
        self._set_review_status(
            f"Next card ({candidate.get('selection_reason', 'unknown')})."
        )
        self._set_review_card(
            front=str(card.get("front") or ""),
            back=str(card.get("back") or ""),
            show_back=False,
        )
        self._set_next_intervals(candidate.get("next_intervals"))
        self._set_review_controls(show_answer_enabled=True, ratings_enabled=False)

    async def end_review_session_if_needed(self) -> None:
        teardown_request = self._review_session_teardown_request()
        if teardown_request is None:
            return
        service = self._scope_service()
        if service is None:
            self._pending_review_session_teardown = teardown_request
            return
        try:
            await service.end_review_session(**teardown_request)
        except Exception:
            self._pending_review_session_teardown = teardown_request
            logger.opt(exception=True).warning(
                "Failed to end review session {}",
                teardown_request.get("review_session_id"),
            )
            return

        self._pending_review_session_teardown = None
        if self.current_review_session_id == teardown_request.get("review_session_id"):
            self._bump_review_presentation()
            self.current_review_session_id = None
            self.current_review_card = None
            self.current_review_session_mode = None
