"""Kanban board screen (TASK-18934, ADR-237, ADR-418).

A keyboard-first destination screen hosting the unified Local SQLite and
Backlog.md Kanban board UI:
columns ←/→ (arrows or ``h``/``l``), cards ↑/↓ (or ``k``/``j``), Enter
focuses the card detail inspector, ``Shift+H``/``Shift+L`` move the
selected card to the adjacent column, ``Shift+K``/``Shift+J`` reorder
within the column, ``b`` switches/manages boards, ``c`` manages local
columns, ``n`` creates a card, ``e`` edits, ``m`` moves via dialog,
``x`` edits checklists/AC, ``a`` archives, ``d`` deletes, ``/`` focuses
the filter, ``r`` refreshes.

The snapshot loader is injectable (``snapshot_loader``) so pure board
logic tests run without a store; the default loader resolves
``app_instance.kanban_board_catalog`` (falling back to a lightweight
on-the-fly ``KanbanBoardCatalog`` over ``app_instance.local_kanban_service``).
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from textual import events, on, work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Container, HorizontalScroll
from textual.message_pump import NoActiveAppError
from textual.timer import Timer
from textual.widgets import Button, Input, Select, Static, TextArea

from tldw_chatbook.Constants import (
    KANBAN_NAV_CONTEXT_BOARD_KEY,
    KANBAN_NAV_CONTEXT_CARD_ID,
    KANBAN_NAV_CONTEXT_COLUMN,
)
from tldw_chatbook.Widgets.workbench_focus import (
    WorkbenchPaneTarget,
    focus_relative_workbench_pane,
)
if TYPE_CHECKING:
    from tldw_chatbook.Kanban_Interop.board_catalog import KanbanBoardCatalog
    from tldw_chatbook.UI.Kanban.board_modals import (
        BoardSwitcherAction,
        CardEditorResult,
        ColumnManagerAction,
    )
    from tldw_chatbook.UI.Kanban.board_models import (
        BoardRef,
        BoardSnapshot,
        CardView,
        SelectionState,
    )
from tldw_chatbook.UI.Navigation.base_app_screen import BaseAppScreen
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog

SnapshotLoader = Callable[[], Awaitable["BoardSnapshot"]]


def _board_models():
    from tldw_chatbook.UI.Kanban import board_models

    return board_models


def _board_widgets():
    from tldw_chatbook.UI.Kanban import board_widgets

    return board_widgets

_BOARD_LOADING_MESSAGE = "Loading board..."
_NO_BOARDS_HINT = "No kanban board yet — press n to create one (To Do / Doing / Done)."

_KANBAN_SHORTCUT_SPECS: tuple[tuple[str, str, str], ...] = (
    ("n", "new", "new_card"),
    ("b", "boards", "switch_board"),
    ("c", "columns", "manage_columns"),
    ("/", "filter", "focus_filter"),
    ("Enter", "detail", "focus_inspector"),
    ("e", "edit", "edit_card"),
    ("m", "move", "move_card_modal"),
    ("r", "refresh", "refresh_board"),
)

_DEFAULT_BOARD_NAME = "Personal"
_DEFAULT_BOARD_LISTS = ("To Do", "Doing", "Done")
_FILTER_DEBOUNCE_SECONDS = 0.12

_NAVIGATION_ACTIONS = frozenset(
    {
        "cursor_left",
        "cursor_right",
        "cursor_up",
        "cursor_down",
    }
)
_MOVE_REORDER_ACTIONS = frozenset(
    {
        "move_card_left",
        "move_card_right",
        "reorder_card_up",
        "reorder_card_down",
    }
)
_CARD_MUTATION_ACTIONS = frozenset(
    {
        "edit_card",
        "move_card_modal",
        "move_card_left",
        "move_card_right",
        "reorder_card_up",
        "reorder_card_down",
        "checklist",
        "archive_card",
    }
)
_FORM_BLOCKED_ACTIONS = (
    _NAVIGATION_ACTIONS
    | _MOVE_REORDER_ACTIONS
    | _CARD_MUTATION_ACTIONS
    | frozenset(
        {
            "switch_board",
            "manage_columns",
            "new_card",
            "delete_card",
            "focus_filter",
            "refresh_board",
            "focus_inspector",
        }
    )
)


def _is_form_control_focused(focused: Any) -> bool:
    """Return True when focus is inside an Input, Select (or its overlay), or TextArea."""
    if isinstance(focused, (Input, Select, TextArea)):
        return True
    if focused is not None:
        for ancestor in getattr(focused, "ancestors", ()):
            if isinstance(ancestor, Select):
                return True
    return False


class KanbanBoardScreen(BaseAppScreen):
    """The Kanban destination: unified Local SQLite & Backlog.md board."""

    # Styles live in tldw_chatbook/css/features/_kanban.tcss (screen_feature_kanban.tcss).

    BINDINGS = (
        Binding("left", "cursor_left", "Left", show=False, priority=True),
        Binding("right", "cursor_right", "Right", show=False, priority=True),
        Binding("up", "cursor_up", "Up", show=False, priority=True),
        Binding("down", "cursor_down", "Down", show=False, priority=True),
        Binding("h", "cursor_left", "Left", show=False),
        Binding("l", "cursor_right", "Right", show=False),
        Binding("k", "cursor_up", "Up", show=False),
        Binding("j", "cursor_down", "Down", show=False),
        Binding("H", "move_card_left", "Move ←", key_display="Shift+H"),
        Binding("L", "move_card_right", "Move →", key_display="Shift+L"),
        Binding("K", "reorder_card_up", "Reorder ↑", key_display="Shift+K"),
        Binding("J", "reorder_card_down", "Reorder ↓", key_display="Shift+J"),
        Binding("enter", "focus_inspector", "Card detail"),
        Binding("escape", "focus_board", "Board", show=False),
        Binding("b", "switch_board", "Boards"),
        Binding("c", "manage_columns", "Columns"),
        Binding("n", "new_card", "New card"),
        Binding("e", "edit_card", "Edit"),
        Binding("m", "move_card_modal", "Move"),
        Binding("x", "checklist", "Checklist"),
        Binding("a", "archive_card", "Archive"),
        Binding("d", "delete_card", "Delete"),
        Binding("/", "focus_filter", "Filter", show=False),
        Binding("r", "refresh_board", "Refresh"),
    )

    def __init__(
        self, app_instance: Any, screen_name: str = "kanban", **kwargs: Any
    ) -> None:
        super().__init__(app_instance, screen_name, **kwargs)
        #: Injectable for tests; None means the default catalog loader.
        self.snapshot_loader: SnapshotLoader | None = None
        models = _board_models()
        self.snapshot: BoardSnapshot | None = None
        self.visible_snapshot: BoardSnapshot | None = None
        self.filter_state = models.FilterState()
        self.selection = models.SelectionState()
        self.active_board_key: str = ""
        self._active_board_ref: BoardRef | None = None
        self._column_limits: dict[str, int] = {}
        self._filter_debounce_timer: Timer | None = None
        self._reselect_card_id: str | None = None
        self._bootstrap_in_flight = False
        #: Column name -> store list id (from the last loaded snapshot).
        self._list_ids_by_status: dict[str, int] = {}
        self._column_widget_counter: dict[str, int] = {}
        #: Pending deep-link targets set by ``apply_navigation_context``.
        self._pending_nav_board_key: str | None = None
        self._pending_nav_column: str | None = None
        self._pending_nav_card_id: str | None = None
        #: Cached lightweight fallback catalog when app_instance lacks one.
        self._fallback_catalog: KanbanBoardCatalog | None = None
        self._fallback_catalog_service: Any = None
        #: Serializes board mutations so rapid keypresses cannot race on stale snapshots.
        self._mutation_lock = asyncio.Lock()

    def _is_active_screen(self) -> bool:
        """Return True when this screen is mounted, attached, and currently active."""
        if not self.is_mounted or not self.is_attached:
            return False
        try:
            return self.app.screen is self
        except Exception:  # noqa: BLE001 — empty screen stack during teardown
            return False

    # -- compose / lifecycle --------------------------------------------------

    def compose_content(self) -> ComposeResult:
        widgets = _board_widgets()
        with Container(id="kanban-board-root"):
            yield widgets.BoardHeader("Kanban")
            yield widgets.BoardFilterBar()
            with (
                HorizontalScroll(id="kanban-board-columns"),
                HorizontalScroll(id="kanban-column-strip"),
            ):
                yield Static(_BOARD_LOADING_MESSAGE, id="kanban-board-loading")
            yield widgets.CardInspector(
                id="kanban-card-inspector",
                classes="kanban-inspector-compact",
            )

    def on_mount(self) -> None:
        self._sync_inspector_compact_state(None)
        self._sync_footer_shortcuts()
        self.refresh_board()
        strip = self.query_one("#kanban-board-columns")
        self.call_after_refresh(lambda: self.set_focus(strip))

    def on_screen_resume(self) -> None:
        self._sync_footer_shortcuts()
        self.refresh_board()

    def on_resize(self, _event: Any = None) -> None:
        if self.is_mounted:
            self._sync_inspector_compact_state(self._selected_card())

    def on_descendant_focus(self, event: events.DescendantFocus) -> None:
        del event
        if self.is_mounted:
            self._sync_footer_shortcuts()

    def on_descendant_blur(self, event: events.DescendantBlur) -> None:
        del event
        if self.is_mounted:
            self._sync_footer_shortcuts()

    def _sync_inspector_compact_state(self, selected: CardView | None) -> None:
        """Compact the card inspector to 3 rows when empty so the board keeps room."""
        try:
            inspector = self.query_one("#kanban-card-inspector")
        except Exception:  # noqa: BLE001
            return
        inspector.set_class(selected is None, "kanban-inspector-compact")

    def _sync_footer_shortcuts(self) -> None:
        """Publish truthful ADR-299 Kanban footer shortcuts based on live state."""
        focused = self.focused
        if focused is None:
            try:
                focused = self.app.focused
            except NoActiveAppError:
                focused = None
        if _is_form_control_focused(focused):
            self.register_footer_shortcuts(
                source="kanban",
                shortcuts=(("Esc", "board"),),
            )
            return
        has_card = self._selected_card() is not None
        shortcuts = []
        for key, label, action_name in _KANBAN_SHORTCUT_SPECS:
            enabled = bool(self.check_action(action_name, ()))
            if action_name == "focus_inspector":
                enabled = enabled and has_card
            shortcuts.append((key, label, enabled))
        self.register_footer_shortcuts(source="kanban", shortcuts=tuple(shortcuts))

    def on_unmount(self) -> None:
        self._stop_filter_debounce()

    def _stop_filter_debounce(self) -> None:
        if self._filter_debounce_timer is not None:
            self._filter_debounce_timer.stop()
            self._filter_debounce_timer = None

    # -- navigation context (deep link) ---------------------------------------

    def apply_navigation_context(self, context: Mapping[str, Any]) -> None:
        """Apply deep-link targets (board, column, card) pre-mount or live."""
        if not isinstance(context, Mapping):
            return
        raw_board = context.get(KANBAN_NAV_CONTEXT_BOARD_KEY)
        raw_column = context.get(KANBAN_NAV_CONTEXT_COLUMN)
        raw_card = context.get(KANBAN_NAV_CONTEXT_CARD_ID)

        board_key = str(raw_board).strip() if raw_board is not None else ""
        column = str(raw_column).strip() if raw_column is not None else ""
        card_id = str(raw_card).strip() if raw_card is not None else ""

        if not board_key and not column and not card_id:
            return

        if board_key:
            if board_key != self.active_board_key:
                self._column_limits.clear()
                self._reset_filters()
            self.active_board_key = board_key
            self._pending_nav_board_key = board_key
        if column:
            self._pending_nav_column = column
        if card_id:
            self._pending_nav_card_id = card_id
            # Clear active filters so a deep-linked card is never hidden by a stale filter.
            self._reset_filters()

        if self.is_mounted:
            self.refresh_board()

    # -- catalog & adapter resolution -----------------------------------------

    def _get_catalog(self) -> KanbanBoardCatalog | None:
        """Resolve ``app_instance.kanban_board_catalog`` or build a lightweight fallback."""
        app_owner = self.app_instance
        try:
            catalog = app_owner.kanban_board_catalog
        except AttributeError:
            catalog = None
        if catalog is not None:
            return catalog
        try:
            service = app_owner.local_kanban_service
        except AttributeError:
            service = None
        if service is None:
            return None
        if (
            self._fallback_catalog is None
            or self._fallback_catalog_service is not service
        ):
            fallback_cfg: dict[str, dict[str, Any]] = {}

            def _save(section: str, key: str, value: Any) -> bool:
                fallback_cfg.setdefault(section, {})[key] = (
                    list(value) if isinstance(value, list) else value
                )
                return True

            from tldw_chatbook.Kanban_Interop.board_catalog import (  # noqa: PLC0415
                KanbanBoardCatalog,
            )

            self._fallback_catalog = KanbanBoardCatalog(
                local_service=service,
                app_config_getter=lambda: fallback_cfg,
                config_reader=lambda section: fallback_cfg.get(section, {}),
                config_saver=_save,
            )
            self._fallback_catalog_service = service
        return self._fallback_catalog

    def _current_board_ref(self) -> BoardRef | None:
        if self.snapshot is not None:
            return self.snapshot.board_ref
        return self._active_board_ref

    # -- data loading ---------------------------------------------------------

    def refresh_board(self) -> None:
        """Reload the snapshot off the render path (exclusive worker)."""
        self._load_and_apply()

    @work(exclusive=True, group="kanban-board-refresh")
    async def _load_and_apply(self) -> None:
        loader = self.snapshot_loader or self._default_snapshot_loader
        snapshot = None
        try:
            snapshot = await loader()
            if not self.is_mounted or not self.is_attached:
                return
            await self._apply_snapshot(snapshot)
        except Exception as exc:  # noqa: BLE001 — a failed load toasts, never crashes
            if self.is_mounted and self.is_attached:
                self.notify(
                    f"Kanban board load failed: {exc}", severity="error", markup=False
                )
                # TASK-56601: this load may have cancelled one that had already
                # removed the columns. In this worker, so a newer load cancels it.
                strip = self.query("#kanban-column-strip")
                if (
                    snapshot is None
                    and strip
                    and all(child._pruning for child in strip.first().children)
                ):
                    try:
                        await self._render_board()
                    except Exception as error:  # noqa: BLE001 — as above
                        self.notify(
                            f"Kanban board could not be drawn: {error}",
                            severity="error",
                            markup=False,
                        )

    async def _default_snapshot_loader(self) -> BoardSnapshot:
        """Resolve the active board via ``KanbanBoardCatalog`` and load its snapshot."""
        models = _board_models()
        catalog = self._get_catalog()
        if catalog is None:
            return models.BoardSnapshot(
                board_id=None, board_name="Kanban", statuses=(), columns={}
            )

        pending_board_key = self._pending_nav_board_key
        target_key = pending_board_key or self.active_board_key
        if not target_key:
            target_key = await asyncio.to_thread(catalog.get_last_board_key)

        board_ref: BoardRef | None = None
        if target_key:
            board_ref = await catalog.resolve_board(
                target_key, allow_lazy_local_skip=True
            )
            if board_ref is not None:
                self._pending_nav_board_key = None
            elif pending_board_key:
                self._pending_nav_board_key = None
                self._pending_nav_column = None
                self._pending_nav_card_id = None
                self.notify(
                    f"Kanban board not found: {pending_board_key}",
                    severity="warning",
                    markup=False,
                )

        if board_ref is None:
            first_fn = getattr(catalog, "first_default_board", None)
            if callable(first_fn):
                board_ref = await first_fn(allow_lazy_local_skip=True)
            else:
                boards = await catalog.list_boards(allow_lazy_local_skip=True)
                board_ref = boards[0] if boards else None
            if board_ref is None:
                self.active_board_key = ""
                self._active_board_ref = None
                return models.BoardSnapshot(
                    board_id=None, board_name="Kanban", statuses=(), columns={}
                )

        self.active_board_key = board_ref.board_key
        self._active_board_ref = board_ref
        return await catalog.load_snapshot(board_ref)

    async def _apply_snapshot(self, snapshot: BoardSnapshot) -> None:
        previous_board_key = (
            self.snapshot.board_ref.board_key
            if self.snapshot is not None and self.snapshot.board_ref is not None
            else (
                f"local:{self.snapshot.board_id}"
                if self.snapshot is not None and self.snapshot.board_id is not None
                else ""
            )
        )
        new_board_key = (
            snapshot.board_ref.board_key
            if snapshot.board_ref is not None
            else (f"local:{snapshot.board_id}" if snapshot.board_id is not None else "")
        )
        board_changed = bool(
            previous_board_key and new_board_key and new_board_key != previous_board_key
        )
        models = _board_models()
        if board_changed:
            self._column_limits.clear()
            self.selection = models.SelectionState()
        if snapshot.board_ref is not None:
            self.active_board_key = snapshot.board_ref.board_key
            self._active_board_ref = snapshot.board_ref

        previous = (
            self.visible_snapshot
            if (self.visible_snapshot is not None and not board_changed)
            else snapshot
        )
        self.snapshot = snapshot
        self.visible_snapshot = models.filter_snapshot(snapshot, self.filter_state)
        if board_changed:
            previous = self.visible_snapshot
        self._list_ids_by_status = dict(snapshot.list_ids)
        self._bootstrap_in_flight = False
        self._pending_nav_board_key = None

        if self._pending_nav_card_id or self._pending_nav_column:
            self._apply_pending_navigation_selection()
        elif self._reselect_card_id is not None:
            self.selection = models.select_after_refresh(
                previous,
                self.visible_snapshot,
                models.SelectionState(
                    card_id=self._reselect_card_id,
                    status=self.selection.status,
                    row=self.selection.row,
                ),
            )
            self._reselect_card_id = None
            self._ensure_selection_within_window()
        else:
            self.selection = models.select_after_refresh(
                previous, self.visible_snapshot, self.selection
            )
            self._ensure_selection_within_window()

        await self._render_board()

    def _apply_pending_navigation_selection(self) -> None:
        models = _board_models()
        visible = self.visible_snapshot
        target_card_id = self._pending_nav_card_id
        target_column = self._pending_nav_column
        self._pending_nav_board_key = None
        self._pending_nav_column = None
        self._pending_nav_card_id = None

        if visible is None:
            return

        if target_card_id:
            for status in visible.statuses:
                for row, card in enumerate(visible.columns.get(status, ())):
                    if card.id == target_card_id:
                        self.selection = models.SelectionState(
                            card_id=card.id, status=status, row=row
                        )
                        self._ensure_selection_within_window()
                        return

        if target_column:
            matched_status = self._match_status_name(visible.statuses, target_column)
            if matched_status is not None:
                cards = visible.columns.get(matched_status, ())
                if cards:
                    self.selection = models.SelectionState(
                        card_id=cards[0].id, status=matched_status, row=0
                    )
                else:
                    self.selection = models.SelectionState(
                        card_id=None, status=matched_status, row=0
                    )
                return

        self.selection = models.select_after_refresh(visible, visible, self.selection)
        self._ensure_selection_within_window()

    @staticmethod
    def _match_status_name(statuses: tuple[str, ...], target: str) -> str | None:
        if target in statuses:
            return target
        folded = target.casefold()
        for status in statuses:
            if status.casefold() == folded:
                return status
        return None

    def _ensure_selection_within_window(self) -> bool:
        """Expand ``_column_limits`` if the selected row sits past the current page."""
        status = self.selection.status
        if not status or self.selection.card_id is None:
            return False
        page_size = _board_widgets().DEFAULT_COLUMN_PAGE_SIZE
        limit = self._column_limits.get(status, page_size)
        if self.selection.row >= limit:
            pages = (self.selection.row // page_size) + 1
            self._column_limits[status] = pages * page_size
            return True
        return False

    # -- render ---------------------------------------------------------------

    async def _render_board(self) -> None:
        visible = self.visible_snapshot
        full = self.snapshot
        if visible is None:
            return
        widgets = _board_widgets()
        self.query_one(widgets.BoardHeader).update_snapshot(
            visible, self.filter_state, full_snapshot=full
        )
        self.query_one(widgets.BoardFilterBar).update_controls(
            full if full is not None else visible,
            self.filter_state,
        )
        strip = self.query_one("#kanban-column-strip")
        await strip.remove_children()
        self._column_widget_counter = {}
        if visible.statuses:
            await strip.mount(
                *[
                    widgets.BoardColumn(
                        status=status,
                        cards=visible.columns.get(status, ()),
                        total_count=(
                            len(full.columns.get(status, ()))
                            if full is not None
                            else None
                        ),
                        visible_limit=self._column_limits.get(
                            status, widgets.DEFAULT_COLUMN_PAGE_SIZE
                        ),
                        selected_card_id=self.selection.card_id,
                        id=self._column_widget_id(status),
                    )
                    for status in visible.statuses
                ]
            )
        elif (
            full is not None
            and full.board_id is None
            and full.board_ref is None
        ):
            await strip.mount(Static(_NO_BOARDS_HINT, id="kanban-board-loading"))
        else:
            has_filter = bool(
                self.filter_state.text.strip()
                or self.filter_state.priority.strip()
                or self.filter_state.label.strip()
            )
            await strip.mount(
                Static(
                    "No cards match the filter."
                    if has_filter
                    else "No cards yet — press n to add one.",
                    id="kanban-board-loading",
                )
            )
        self._render_selection()

    def _render_selection(self) -> None:
        """Keep mounted columns and their scroll offsets when selection changes."""
        widgets = _board_widgets()
        for widget in self.query(widgets.CardWidget):
            widget.set_class(widget.card_view.id == self.selection.card_id, "selected")
        selected = self._selected_card()
        self.query_one(widgets.CardInspector).update_card(selected)
        self._sync_inspector_compact_state(selected)
        self.call_after_refresh(self._reveal_selection)
        self.refresh_bindings()
        self._sync_footer_shortcuts()

        if selected is not None and not selected.details_loaded:
            board_ref = self._current_board_ref()
            catalog = self._get_catalog()
            if board_ref is not None and catalog is not None:
                self._load_card_detail_worker(board_ref, selected.id)

    @work(exclusive=True, group="kanban-card-detail")
    async def _load_card_detail_worker(
        self, board_ref: BoardRef, card_id: str
    ) -> None:
        catalog = self._get_catalog()
        if catalog is None:
            return
        try:
            detailed = await catalog.load_card_detail(board_ref, card_id)
        except Exception:  # noqa: BLE001 — lazy detail load is best-effort
            return
        if detailed is None or not self.is_mounted or not self.is_attached:
            return
        current_ref = self._current_board_ref()
        if current_ref is not None and current_ref.board_key != board_ref.board_key:
            return
        widgets = _board_widgets()
        self._replace_card_in_snapshots(detailed)
        for widget in self.query(widgets.CardWidget):
            if widget.card_view.id == detailed.id:
                widget.update_card(detailed)
                break
        if self.selection.card_id == detailed.id:
            try:
                self.query_one(widgets.CardInspector).update_card(detailed)
            except Exception:  # noqa: BLE001 — screen may have torn down mid-update
                pass

    def _replace_card_in_snapshots(self, updated: CardView) -> None:
        """Patch a single ``CardView`` inside cached snapshots without remounting."""
        if self.snapshot is not None:
            self.snapshot = _replace_card_in_snapshot(self.snapshot, updated)
        if self.visible_snapshot is not None:
            self.visible_snapshot = _replace_card_in_snapshot(
                self.visible_snapshot, updated
            )

    def _reveal_selection(self) -> None:
        for widget in self.query(".kanban-card.selected"):
            widget.scroll_visible(animate=False)

    def _column_widget_id(self, status: str) -> str:
        sanitized = "".join(
            character if character.isascii() and character.isalnum() else "-"
            for character in status
        ).strip("-")
        base = f"kanban-column-{sanitized or 'column'}"
        candidate = base
        suffix = 1
        while candidate in self._column_widget_counter:
            suffix += 1
            candidate = f"{base}-{suffix}"
        self._column_widget_counter[candidate] = 1
        return candidate

    # -- selection ------------------------------------------------------------

    def select_card(self, card_id: int | str) -> None:
        if self.visible_snapshot is None:
            return
        target = str(card_id)
        for status in self.visible_snapshot.statuses:
            for row, card in enumerate(self.visible_snapshot.columns.get(status, ())):
                if card.id == target:
                    self.selection = _board_models().SelectionState(
                        card_id=card.id, status=status, row=row
                    )
                    if self._ensure_selection_within_window():
                        self.call_later(self._render_board)
                    else:
                        self._render_selection()
                    return

    def _selected_card(self) -> CardView | None:
        if self.visible_snapshot is None:
            return None
        return _selected_card(self.visible_snapshot, self.selection.card_id)

    # -- action guards (ADR-299) ----------------------------------------------

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        focused = self.focused if self.focused is not None else self.app.focused
        if _is_form_control_focused(focused) and action in _FORM_BLOCKED_ACTIONS:
            return False
        if isinstance(focused, _board_widgets().CardInspector) and action in (
            _NAVIGATION_ACTIONS | _MOVE_REORDER_ACTIONS
        ):
            return False

        snap = self.snapshot
        caps = (
            snap.capabilities
            if snap is not None
            else _board_models().BoardCapabilities.local_default()
        )
        has_board = snap is None or snap.board_id is not None or snap.board_ref is not None
        has_card = self._selected_card() is not None

        if action == "manage_columns":
            if not caps.can_manage_columns or caps.read_only or not has_board:
                return False
        elif action == "delete_card":
            if not caps.can_delete_cards or caps.read_only or not has_card:
                return False
        elif action == "new_card":
            if caps.read_only:
                return False
        elif action in _CARD_MUTATION_ACTIONS:
            if caps.read_only or not has_card:
                return False
            if action in {"reorder_card_up", "reorder_card_down"} and not caps.can_reorder_cards:
                return False

        return super().check_action(action, parameters)

    # -- navigation actions ---------------------------------------------------

    def action_cursor_left(self) -> None:
        self._move_columns(-1)

    def action_cursor_right(self) -> None:
        self._move_columns(1)

    def action_cursor_up(self) -> None:
        self._move_rows(-1)

    def action_cursor_down(self) -> None:
        self._move_rows(1)

    def _move_columns(self, delta: int) -> None:
        visible = self.visible_snapshot
        if visible is None or not visible.statuses:
            return
        selection = next_column_selection(visible, self.selection, delta)
        if selection is not None:
            self.selection = selection
            if self._ensure_selection_within_window():
                self.call_later(self._render_board)
            else:
                self._render_selection()

    def _move_rows(self, delta: int) -> None:
        visible = self.visible_snapshot
        if visible is None:
            return
        selection = moved_row_selection(visible, self.selection, delta)
        if selection is not None and selection != self.selection:
            self.selection = selection
            if self._ensure_selection_within_window():
                self.call_later(self._render_board)
            else:
                self._render_selection()

    def action_focus_board(self) -> None:
        self.query_one("#kanban-board-columns").focus()

    def action_focus_inspector(self) -> None:
        self.query_one(_board_widgets().CardInspector).focus()

    def action_focus_filter(self) -> None:
        self.query_one("#kanban-filter-text", Input).focus()

    def action_focus_next_workbench_pane(self) -> None:
        """Cycle F6 across Kanban panes: filter -> columns -> inspector."""
        target = focus_relative_workbench_pane(
            self,
            (
                WorkbenchPaneTarget("kanban-filter-bar", ("kanban-filter-text",)),
                WorkbenchPaneTarget("kanban-board-columns", ("kanban-board-columns",)),
                WorkbenchPaneTarget("kanban-card-inspector", ("kanban-card-inspector",)),
            ),
            direction=1,
        )
        if target is not None:
            self._sync_footer_shortcuts()

    def action_refresh_board(self) -> None:
        self.refresh_board()

    # -- board switcher (b) ---------------------------------------------------

    def action_switch_board(self) -> None:
        self._open_board_switcher_worker()

    @work(exclusive=True, group="kanban-board-dialog")
    async def _open_board_switcher_worker(self) -> None:
        catalog = self._get_catalog()
        if catalog is None:
            self.notify(
                "Kanban board catalog is unavailable.",
                severity="warning",
                markup=False,
            )
            return
        try:
            boards = await catalog.list_boards(allow_lazy_local_skip=True)
        except Exception as exc:  # noqa: BLE001
            self.notify(
                f"Failed to list Kanban boards: {exc}",
                severity="error",
                markup=False,
            )
            return
        if not self._is_active_screen():
            return
        from tldw_chatbook.UI.Kanban.board_modals import BoardSwitcherModal

        self.app.push_screen(
            BoardSwitcherModal(boards, current_board_key=self.active_board_key),
            self._handle_board_switcher_action,
        )

    @work(exclusive=True, group="kanban-last-board-key", thread=True)
    def _persist_last_board_key_async(
        self, catalog: KanbanBoardCatalog, board_key: str
    ) -> None:
        try:
            catalog.set_last_board_key(board_key)
        except Exception:  # noqa: BLE001 — best-effort preference persistence
            pass

    def _handle_board_switcher_action(
        self, action: BoardSwitcherAction | None
    ) -> None:
        if action is None:
            return
        catalog = self._get_catalog()
        if catalog is None:
            return

        if action.kind == "select":
            if action.board_key != self.active_board_key:
                self._column_limits.clear()
                self._reset_filters()
            self.active_board_key = action.board_key
            self._persist_last_board_key_async(catalog, action.board_key)
            self.refresh_board()
            return

        if action.kind == "create_local":
            async def _create() -> None:
                created = await catalog.local_adapter.create_board(action.name)
                self._column_limits.clear()
                self._reset_filters()
                self.active_board_key = created.board_key
                self._active_board_ref = created
                await asyncio.to_thread(catalog.set_last_board_key, created.board_key)

            self._run_mutation(_create, None)
            return

        if action.kind == "rename_local":
            async def _rename() -> None:
                ref = await catalog.resolve_board(
                    action.board_key, allow_lazy_local_skip=True
                )
                if ref is None:
                    raise ValueError(f"Board not found: {action.board_key}")
                await catalog.local_adapter.rename_board(ref, action.name)

            self._run_mutation(_rename, None)
            return

        if action.kind == "archive_local":
            self.app.push_screen(
                ConfirmationDialog(
                    title="Archive board?",
                    message=(
                        f'Archive local board "{action.name}"? '
                        "Its columns and cards will be hidden from active boards."
                    ),
                    confirm_label="Archive",
                    cancel_label="Cancel",
                ),
                lambda confirmed: (
                    self._archive_local_board(action.board_key) if confirmed else None
                ),
            )
            return

        if action.kind == "add_backlog":
            async def _add_backlog() -> None:
                added = await asyncio.to_thread(
                    catalog.add_backlog_project, action.path
                )
                self._column_limits.clear()
                self._reset_filters()
                self.active_board_key = added.board_key
                self._active_board_ref = added
                await asyncio.to_thread(catalog.set_last_board_key, added.board_key)

            self._run_mutation(_add_backlog, None)
            return

        if action.kind == "remove_backlog":
            async def _remove_backlog() -> None:
                await asyncio.to_thread(catalog.remove_backlog_project, action.path)
                if action.board_key == self.active_board_key:
                    self._column_limits.clear()
                    self._reset_filters()
                    self.active_board_key = ""
                    self._active_board_ref = None
                    await asyncio.to_thread(catalog.set_last_board_key, "")

            self._run_mutation(_remove_backlog, None)

    def _archive_local_board(self, board_key: str) -> None:
        catalog = self._get_catalog()
        if catalog is None:
            return

        async def _archive() -> None:
            ref = await catalog.resolve_board(board_key, allow_lazy_local_skip=True)
            if ref is None:
                raise ValueError(f"Board not found: {board_key}")
            await catalog.local_adapter.archive_board(ref)
            if board_key == self.active_board_key:
                self._column_limits.clear()
                self._reset_filters()
                self.active_board_key = ""
                self._active_board_ref = None
                await asyncio.to_thread(catalog.set_last_board_key, "")

        self._run_mutation(_archive, None)

    # -- column manager (c) ---------------------------------------------------

    def action_manage_columns(self) -> None:
        snap = self.snapshot
        if snap is None or not snap.capabilities.can_manage_columns or snap.capabilities.read_only:
            return
        columns_data = [
            (
                self._list_ids_by_status[status],
                status,
                len(snap.columns.get(status, ())),
            )
            for status in snap.statuses
            if status in self._list_ids_by_status
        ]
        from tldw_chatbook.UI.Kanban.board_modals import ColumnManagerModal

        self.app.push_screen(
            ColumnManagerModal(columns_data),
            self._handle_column_manager_action,
        )

    def _handle_column_manager_action(
        self, action: ColumnManagerAction | None
    ) -> None:
        if action is None:
            return
        snap = self.snapshot
        board_ref = self._current_board_ref()
        catalog = self._get_catalog()
        if snap is None or board_ref is None or catalog is None:
            return

        if action.kind == "create":
            self._run_mutation(
                lambda: catalog.local_adapter.create_column(board_ref, action.name),
                None,
            )
            return

        if action.kind == "rename" and action.list_id is not None:
            rename_list_id = action.list_id
            self._run_mutation(
                lambda: catalog.local_adapter.rename_column(
                    board_ref, rename_list_id, action.name
                ),
                None,
            )
            return

        if action.kind in {"move_up", "move_down"} and action.list_id is not None:
            ordered = [
                self._list_ids_by_status[status]
                for status in snap.statuses
                if status in self._list_ids_by_status
            ]
            if action.list_id not in ordered:
                return
            idx = ordered.index(action.list_id)
            target = idx - 1 if action.kind == "move_up" else idx + 1
            if target < 0 or target >= len(ordered):
                return
            ordered[idx], ordered[target] = ordered[target], ordered[idx]
            self._run_mutation(
                lambda: catalog.local_adapter.reorder_columns(board_ref, ordered),
                None,
            )
            return

        if action.kind == "archive" and action.list_id is not None:
            card_count = 0
            for status in snap.statuses:
                if self._list_ids_by_status.get(status) == action.list_id:
                    card_count = len(snap.columns.get(status, ()))
                    break
            list_id = action.list_id
            if card_count > 0:
                noun = "card" if card_count == 1 else "cards"
                self.app.push_screen(
                    ConfirmationDialog(
                        title="Archive column?",
                        message=(
                            f'Column "{action.name}" still contains {card_count} {noun}. '
                            "Archive it anyway?"
                        ),
                        confirm_label="Archive",
                        cancel_label="Cancel",
                    ),
                    lambda confirmed: (
                        self._run_mutation(
                            lambda: catalog.local_adapter.archive_column(
                                board_ref, list_id
                            ),
                            None,
                        )
                        if confirmed
                        else None
                    ),
                )
            else:
                self._run_mutation(
                    lambda: catalog.local_adapter.archive_column(board_ref, list_id),
                    None,
                )

    # -- card create / edit (n / e) -------------------------------------------

    def action_new_card(self) -> None:
        snap = self.snapshot
        if snap is None or snap.capabilities.read_only:
            return
        if snap.board_id is None and snap.board_ref is None:
            self._bootstrap_first_board()
            return
        status = self.selection.status or (
            self.visible_snapshot.statuses[0]
            if self.visible_snapshot and self.visible_snapshot.statuses
            else (snap.statuses[0] if snap.statuses else None)
        )
        if status is None:
            hint = (
                "This board has no columns yet — press c to add one."
                if snap.capabilities.can_manage_columns
                else "This board has no columns configured."
            )
            self.notify(hint, severity="warning", markup=False)
            return
        from tldw_chatbook.UI.Kanban.board_modals import CardEditorModal

        self.app.push_screen(
            CardEditorModal(
                statuses=snap.statuses,
                default_status=status,
                capabilities=snap.capabilities,
                available_priorities=snap.available_priorities,
                available_labels=snap.available_labels,
                card=None,
            ),
            self._handle_create_card_result,
        )

    def _handle_create_card_result(self, result: CardEditorResult | None) -> None:
        if result is None:
            return
        board_ref = self._current_board_ref()
        catalog = self._get_catalog()
        if board_ref is not None and catalog is not None:
            from tldw_chatbook.Kanban_Interop.board_source import CardCreatePayload

            adapter = catalog.adapter_for(board_ref)
            payload = CardCreatePayload(
                title=result.title,
                status=result.status,
                description=result.description,
                priority=result.priority,
                due_date=result.due_date,
                labels=result.labels,
                assignees=result.assignees,
                milestone=result.milestone,
            )

            async def _create() -> None:
                created = await adapter.create_card(board_ref, payload)
                self._reselect_card_id = created.id

            self._run_mutation(_create, None)
            return

        list_id = self._list_ids_by_status.get(result.status)
        if list_id is None:
            return
        self._run_mutation(
            lambda: self._create_card_operation(list_id, result.title), None
        )

    async def _create_card_operation(self, list_id: int, title: str) -> None:
        app_owner = self.app_instance
        try:
            service = app_owner.local_kanban_service
        except AttributeError:
            service = None
        if service is not None:
            await service.create_card(
                list_id, {"title": title, "client_id": str(uuid4())}
            )

    def action_edit_card(self) -> None:
        snap = self.snapshot
        card = self._selected_card()
        if snap is None or snap.capabilities.read_only or card is None:
            return
        self._open_edit_card_worker(card)

    @work(exclusive=True, group="kanban-board-dialog")
    async def _open_edit_card_worker(self, card: CardView) -> None:
        snap = self.snapshot
        if snap is None:
            return
        board_ref = self._current_board_ref()
        catalog = self._get_catalog()
        expected_fingerprint: tuple[int, int] | None = None

        if board_ref is not None and catalog is not None:
            adapter = catalog.adapter_for(board_ref)
            if not card.details_loaded:
                try:
                    loaded = await catalog.load_card_detail(board_ref, card.id)
                except Exception as exc:  # noqa: BLE001
                    self.notify(
                        f"Failed to load card details: {exc}",
                        severity="error",
                        markup=False,
                    )
                    return
                if loaded is None:
                    self.notify(
                        f"Card {card.display_id} is no longer available — refreshed board.",
                        severity="warning",
                        markup=False,
                    )
                    self.refresh_board()
                    return
                card = loaded
                self._replace_card_in_snapshots(loaded)
            if board_ref.source_kind == "backlog_md":
                get_fp = getattr(adapter, "get_card_fingerprint", None)
                if callable(get_fp):
                    try:
                        expected_fingerprint = await asyncio.to_thread(get_fp, card.id)
                    except Exception as exc:  # noqa: BLE001
                        self.notify(
                            f"Failed to read card file state: {exc}",
                            severity="error",
                            markup=False,
                        )
                        self.refresh_board()
                        return

        if not self._is_active_screen():
            return
        from tldw_chatbook.UI.Kanban.board_modals import CardEditorModal

        self.app.push_screen(
            CardEditorModal(
                statuses=snap.statuses,
                default_status=card.status,
                capabilities=snap.capabilities,
                available_priorities=snap.available_priorities,
                available_labels=snap.available_labels,
                card=card,
            ),
            lambda result: self._handle_edit_card_result(
                card, result, expected_fingerprint
            ),
        )

    def _handle_edit_card_result(
        self,
        original: CardView,
        result: CardEditorResult | None,
        expected_fingerprint: tuple[int, int] | None,
    ) -> None:
        if result is None:
            return
        board_ref = self._current_board_ref()
        catalog = self._get_catalog()
        if board_ref is None or catalog is None:
            return
        from tldw_chatbook.Kanban_Interop.board_source import CardUpdatePayload

        adapter = catalog.adapter_for(board_ref)
        payload = CardUpdatePayload(
            title=result.title,
            status=result.status,
            description=result.description,
            priority=result.priority,
            due_date=result.due_date,
            labels=result.labels,
            assignees=result.assignees,
            milestone=result.milestone,
            clear_priority=result.clear_priority,
            clear_due_date=result.clear_due_date,
            clear_milestone=result.clear_milestone,
            expected_fingerprint=expected_fingerprint,
        )
        self._run_mutation(
            lambda: adapter.update_card(board_ref, original.id, payload),
            original.id,
        )

    # -- move / reorder (H/L, m, K/J) -----------------------------------------

    def action_move_card_left(self) -> None:
        self._move_selected_card(-1)

    def action_move_card_right(self) -> None:
        self._move_selected_card(1)

    def action_move_card_modal(self) -> None:
        snap = self.snapshot
        card = self._selected_card()
        if snap is None or snap.capabilities.read_only or card is None or not snap.statuses:
            return
        from tldw_chatbook.UI.Kanban.board_modals import MoveCardModal

        self.app.push_screen(
            MoveCardModal(
                statuses=snap.statuses,
                current_status=card.status,
                card_title=card.title,
            ),
            lambda target_status: self._move_card_to_status(card, target_status),
        )

    def _move_selected_card(self, delta: int) -> None:
        card = self._selected_card()
        visible = self.visible_snapshot
        if card is None or visible is None or not visible.statuses:
            return
        if self.snapshot is not None and self.snapshot.capabilities.read_only:
            return
        try:
            current_index = visible.statuses.index(card.status)
        except ValueError:
            return
        target_index = current_index + delta
        if target_index < 0 or target_index >= len(visible.statuses):
            return
        target_status = visible.statuses[target_index]
        self._move_card_to_status(card, target_status)

    def _move_card_to_status(
        self, card: CardView, target_status: str | None
    ) -> None:
        if not target_status or target_status == card.status:
            return
        board_ref = self._current_board_ref()
        catalog = self._get_catalog()
        if board_ref is not None and catalog is not None:
            adapter = catalog.adapter_for(board_ref)
            self._run_mutation(
                lambda: adapter.move_card(board_ref, card.id, target_status),
                card.id,
            )
            return

        target_list_id = self._list_ids_by_status.get(target_status)
        if target_list_id is None:
            return
        self._run_mutation(
            lambda: self._move_card_operation(card.id, target_list_id), card.id
        )

    async def _move_card_operation(
        self, card_id: int | str, target_list_id: int
    ) -> None:
        app_owner = self.app_instance
        try:
            service = app_owner.local_kanban_service
        except AttributeError:
            service = None
        if service is not None:
            await service.move_card(int(card_id), {"target_list_id": target_list_id})

    def action_reorder_card_up(self) -> None:
        self._reorder_selected_card(-1)

    def action_reorder_card_down(self) -> None:
        self._reorder_selected_card(1)

    def _reorder_selected_card(self, delta: int) -> None:
        snap = self.snapshot
        visible = self.visible_snapshot
        card = self._selected_card()
        if (
            snap is None
            or visible is None
            or card is None
            or snap.capabilities.read_only
            or not snap.capabilities.can_reorder_cards
        ):
            return
        visible_cards = visible.columns.get(card.status, ())
        visible_ids = [c.id for c in visible_cards]
        if card.id not in visible_ids:
            return
        vis_idx = visible_ids.index(card.id)
        vis_target = vis_idx + delta
        if vis_target < 0 or vis_target >= len(visible_ids):
            return
        neighbor_id = visible_ids[vis_target]

        full_ids = [c.id for c in snap.columns.get(card.status, ())]
        if card.id not in full_ids or neighbor_id not in full_ids:
            return
        full_ids.remove(card.id)
        neighbor_pos = full_ids.index(neighbor_id)
        insert_pos = neighbor_pos if delta < 0 else neighbor_pos + 1
        full_ids.insert(insert_pos, card.id)

        board_ref = self._current_board_ref()
        catalog = self._get_catalog()
        if board_ref is None or catalog is None:
            return
        adapter = catalog.adapter_for(board_ref)
        self._run_mutation(
            lambda: adapter.reorder_cards(board_ref, card.status, full_ids),
            card.id,
        )

    # -- checklist (x) --------------------------------------------------------

    def action_checklist(self) -> None:
        snap = self.snapshot
        card = self._selected_card()
        if snap is None or snap.capabilities.read_only or card is None:
            return
        self._open_checklist_worker(card)

    @work(exclusive=True, group="kanban-board-dialog")
    async def _open_checklist_worker(self, card: CardView) -> None:
        snap = self.snapshot
        board_ref = self._current_board_ref()
        catalog = self._get_catalog()
        if snap is None or board_ref is None or catalog is None:
            return
        if not card.details_loaded:
            try:
                loaded = await catalog.load_card_detail(board_ref, card.id)
            except Exception as exc:  # noqa: BLE001
                self.notify(
                    f"Failed to load checklist: {exc}",
                    severity="error",
                    markup=False,
                )
                return
            if loaded is None:
                self.notify(
                    f"Card {card.display_id} is no longer available — refreshed board.",
                    severity="warning",
                    markup=False,
                )
                self.refresh_board()
                return
            card = loaded
            self._replace_card_in_snapshots(loaded)

        adapter = catalog.adapter_for(board_ref)
        target_card_id = card.id

        async def _on_toggle(
            checklist_id: str, item_id: str, checked: bool
        ) -> CardView:
            updated = await adapter.toggle_checklist_item(
                board_ref, target_card_id, checklist_id, item_id, checked
            )
            self._replace_card_in_snapshots(updated)
            return updated

        on_add = None
        if snap.capabilities.can_add_checklist_items and not snap.capabilities.read_only:

            async def _on_add(text: str) -> CardView:
                updated = await adapter.add_checklist_item(
                    board_ref, target_card_id, text
                )
                self._replace_card_in_snapshots(updated)
                return updated

            on_add = _on_add

        if not self._is_active_screen():
            return
        from tldw_chatbook.UI.Kanban.board_modals import ChecklistModal

        self.app.push_screen(
            ChecklistModal(
                card=card,
                read_only=snap.capabilities.read_only,
                on_toggle=_on_toggle,
                on_add=on_add,
            ),
            lambda changed: self.refresh_board() if changed else None,
        )

    # -- archive / delete (a / d) ---------------------------------------------

    def action_archive_card(self) -> None:
        snap = self.snapshot
        card = self._selected_card()
        if snap is None or snap.capabilities.read_only or card is None:
            return
        board_ref = self._current_board_ref()
        catalog = self._get_catalog()
        if board_ref is None or catalog is None:
            return
        adapter = catalog.adapter_for(board_ref)
        self.app.push_screen(
            ConfirmationDialog(
                title="Archive card?",
                message=f"Archive {card.display_id}: {card.title}?",
                confirm_label="Archive",
                cancel_label="Cancel",
            ),
            lambda confirmed: (
                self._run_mutation(
                    lambda: adapter.archive_card(board_ref, card.id), None
                )
                if confirmed
                else None
            ),
        )

    def action_delete_card(self) -> None:
        snap = self.snapshot
        card = self._selected_card()
        if (
            snap is None
            or snap.capabilities.read_only
            or not snap.capabilities.can_delete_cards
            or card is None
        ):
            return
        board_ref = self._current_board_ref()
        catalog = self._get_catalog()
        if board_ref is None or catalog is None:
            return
        adapter = catalog.adapter_for(board_ref)
        self.app.push_screen(
            ConfirmationDialog(
                title="Delete card?",
                message=f"Delete {card.display_id}: {card.title}? This cannot be undone.",
                confirm_label="Delete",
                cancel_label="Cancel",
            ),
            lambda confirmed: (
                self._run_mutation(
                    lambda: adapter.delete_card(board_ref, card.id), None
                )
                if confirmed
                else None
            ),
        )

    # -- empty-store bootstrap ------------------------------------------------

    def _bootstrap_first_board(self) -> None:
        """User-initiated (n on an empty store): create the default board."""
        if self._bootstrap_in_flight:
            return
        self._bootstrap_in_flight = True
        self._run_mutation(self._bootstrap_first_board_operation, None)

    async def _bootstrap_first_board_operation(self) -> None:
        catalog = self._get_catalog()
        if catalog is not None:
            created = await catalog.local_adapter.create_board(
                _DEFAULT_BOARD_NAME,
                columns=_DEFAULT_BOARD_LISTS,
            )
            self.active_board_key = created.board_key
            self._active_board_ref = created
            await asyncio.to_thread(catalog.set_last_board_key, created.board_key)
            return

        app_owner = self.app_instance
        try:
            service = app_owner.local_kanban_service
        except AttributeError:
            service = None
        if service is None:
            return
        board = await service.create_board(
            {"name": _DEFAULT_BOARD_NAME, "client_id": str(uuid4())}
        )
        board_id = int(board["id"])
        for position, name in enumerate(_DEFAULT_BOARD_LISTS):
            await service.create_list(
                board_id,
                {"name": name, "position": position, "client_id": str(uuid4())},
            )

    # -- mutation worker ------------------------------------------------------

    def _run_mutation(self, operation: Any, reselect_hint: Any) -> None:
        if self._mutation_lock.locked():
            if asyncio.iscoroutine(operation):
                operation.close()
            return
        self._run_mutation_worker(operation, reselect_hint)

    @work(exclusive=False, group="kanban-board-mutation")
    async def _run_mutation_worker(self, operation: Any, reselect_hint: Any) -> None:
        from tldw_chatbook.Kanban_Interop.board_source import (
            ReadOnlyBoardError,
            StaleCardConflictError,
        )

        async with self._mutation_lock:
            try:
                awaitable = operation() if callable(operation) else operation
                await awaitable
            except StaleCardConflictError:
                if self.is_mounted and self.is_attached:
                    self.notify(
                        "Task changed on disk — reloaded latest version.",
                        severity="warning",
                        markup=False,
                    )
                    self._bootstrap_in_flight = False
                    self.refresh_board()
                return
            except ReadOnlyBoardError as exc:
                if self.is_mounted and self.is_attached:
                    self.notify(
                        f"Board is read-only: {exc}",
                        severity="warning",
                        markup=False,
                    )
                self._bootstrap_in_flight = False
                return
            except Exception as exc:  # noqa: BLE001 — mutations toast, never crash
                if self.is_mounted and self.is_attached:
                    self.notify(
                        f"Kanban change failed: {exc}", severity="error", markup=False
                    )
                self._bootstrap_in_flight = False
                return
            if isinstance(reselect_hint, (int, str)) and not isinstance(
                reselect_hint, bool
            ):
                self._reselect_card_id = str(reselect_hint)
            if self.is_mounted and self.is_attached:
                self.refresh_board()

    # -- filters & toolbar buttons --------------------------------------------

    def _reset_filters(self) -> None:
        self._stop_filter_debounce()
        self.filter_state = _board_models().FilterState()
        if not self.is_mounted:
            return
        try:
            text_input = self.query_one("#kanban-filter-text", Input)
            with text_input.prevent(Input.Changed):
                text_input.value = ""
        except Exception:  # noqa: BLE001
            pass
        for sel_id in ("#kanban-filter-priority", "#kanban-filter-label"):
            try:
                sel = self.query_one(sel_id, Select)
                with sel.prevent(Select.Changed):
                    sel.value = ""
            except Exception:  # noqa: BLE001
                pass

    def _recompute_filtered_state(self) -> None:
        if self.snapshot is None:
            return
        models = _board_models()
        previous = self.visible_snapshot or self.snapshot
        self.visible_snapshot = models.filter_snapshot(self.snapshot, self.filter_state)
        self.selection = models.select_after_refresh(
            previous, self.visible_snapshot, self.selection
        )
        self._ensure_selection_within_window()

    def _apply_filter_render(self) -> None:
        self._filter_debounce_timer = None
        if self.snapshot is None:
            return
        self._recompute_filtered_state()
        self.call_later(self._render_board)

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id != "kanban-filter-text":
            return
        self.filter_state = replace(self.filter_state, text=event.value)
        if self.snapshot is None:
            return
        self._recompute_filtered_state()
        self._stop_filter_debounce()
        self._filter_debounce_timer = self.set_timer(
            _FILTER_DEBOUNCE_SECONDS,
            self._apply_filter_render,
        )

    @on(Select.Changed, "#kanban-filter-priority")
    def _on_priority_filter_changed(self, event: Select.Changed) -> None:
        value = event.value.strip() if isinstance(event.value, str) else ""
        if value == self.filter_state.priority:
            return
        self.filter_state = replace(self.filter_state, priority=value)
        self._stop_filter_debounce()
        self._apply_filter_render()

    @on(Select.Changed, "#kanban-filter-label")
    def _on_label_filter_changed(self, event: Select.Changed) -> None:
        value = event.value.strip() if isinstance(event.value, str) else ""
        if value == self.filter_state.label:
            return
        self.filter_state = replace(self.filter_state, label=value)
        self._stop_filter_debounce()
        self._apply_filter_render()

    @on(Button.Pressed)
    def _on_board_button_pressed(self, event: Button.Pressed) -> None:
        button = event.button
        button_id = button.id
        if button_id == "kanban-btn-boards":
            event.stop()
            self.action_switch_board()
            return
        if button_id == "kanban-btn-columns":
            event.stop()
            self.action_manage_columns()
            return
        if button_id == "kanban-btn-new-card":
            event.stop()
            self.action_new_card()
            return
        if button.has_class("kanban-show-more"):
            event.stop()
            status = getattr(button, "status", None)
            if isinstance(status, str) and status:
                page_size = _board_widgets().DEFAULT_COLUMN_PAGE_SIZE
                current = self._column_limits.get(status, page_size)
                self._column_limits[status] = current + page_size
                self.call_later(self._render_board)


# -- pure helpers (tested) ----------------------------------------------------


def _replace_card_in_snapshot(
    snapshot: BoardSnapshot, updated: CardView
) -> BoardSnapshot:
    changed = False
    new_columns: dict[str, tuple[CardView, ...]] = {}
    for status, cards in snapshot.columns.items():
        replaced = tuple(
            updated if card.id == updated.id else card for card in cards
        )
        if replaced is not cards and any(
            a is not b for a, b in zip(replaced, cards)
        ):
            changed = True
        new_columns[status] = replaced
    if not changed:
        return snapshot
    return replace(snapshot, columns=new_columns)


def next_column_selection(
    snapshot: BoardSnapshot, selection: SelectionState, delta: int
) -> SelectionState | None:
    """The selection after moving one column in ``delta`` direction.

    Empty columns are skipped (upstream's behavior): the cursor lands on
    the nearest column in that direction that holds a card, keeping the
    current row when it fits.
    """
    if not snapshot.statuses:
        return None
    current_status = selection.status or snapshot.statuses[0]
    try:
        current_index = snapshot.statuses.index(current_status)
    except ValueError:
        current_index = 0
    ordered = range(
        current_index + delta,
        len(snapshot.statuses) if delta > 0 else -1,
        delta,
    )
    for index in ordered:
        cards = snapshot.columns.get(snapshot.statuses[index], ())
        if cards:
            row = max(0, min(selection.row, len(cards) - 1))
            return _board_models().SelectionState(
                card_id=cards[row].id, status=snapshot.statuses[index], row=row
            )
    return None


def moved_row_selection(
    snapshot: BoardSnapshot, selection: SelectionState, delta: int
) -> SelectionState | None:
    """The selection after moving one row within the current column."""
    if selection.status is None:
        return None
    cards = snapshot.columns.get(selection.status, ())
    if not cards:
        return None
    row = max(0, min(selection.row + delta, len(cards) - 1))
    return _board_models().SelectionState(
        card_id=cards[row].id, status=selection.status, row=row
    )


def _selected_card(
    snapshot: BoardSnapshot, card_id: int | str | None
) -> CardView | None:
    if card_id is None:
        return None
    target = str(card_id)
    for cards in snapshot.columns.values():
        for card in cards:
            if card.id == target:
                return card
    return None
