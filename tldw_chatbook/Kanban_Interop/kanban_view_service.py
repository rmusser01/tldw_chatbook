"""App-free, Textual-free Kanban view service (ADR-250, ADR-385 Rule 5 Step 1).

Owns Kanban board resolution, deep-link navigation context, filtering,
refresh-stable selection, lazy card detail loading, and serialized
capability-gated card/checklist/board mutations so both Textual and Ratatui
clients share one host authority without importing Textual or the app object.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

from .board_catalog import KanbanBoardCatalog
from .board_models import (
    BoardCapabilities,
    BoardRef,
    BoardSnapshot,
    CardView,
    FilterState,
    SelectionState,
    filter_snapshot,
    find_card_by_id,
    moved_row_selection,
    next_column_selection,
    replace_card_in_snapshot,
    select_after_refresh,
)
from .board_source import (
    CardCreatePayload,
    CardUpdatePayload,
    ReadOnlyBoardError,
    StaleCardConflictError,
)
from .local_board_adapter import DEFAULT_LOCAL_BOARD_NAME, DEFAULT_LOCAL_COLUMNS

VALID_KANBAN_DIRECTIONS: tuple[str, ...] = ("left", "right", "up", "down")
VALID_KANBAN_DIRECTIONS_SET: frozenset[str] = frozenset(VALID_KANBAN_DIRECTIONS)
VALID_KANBAN_SOURCE_KINDS_SET: frozenset[str] = frozenset({"local", "backlog_md", "none"})
VALID_KANBAN_ORIGINS_SET: frozenset[str] = frozenset({"local_db", "config", "workspace"})

_NO_BOARDS_HINT = (
    "No kanban board yet — press n to create one (To Do / Doing / Done)."
)
_NO_CATALOG_HINT = "Kanban board catalog is unavailable."

KanbanSnapshotLoader = Callable[[], Awaitable[BoardSnapshot]]
KanbanBoardsLoader = Callable[[], Awaitable[Sequence[BoardRef]]]
KanbanChangeListener = Callable[["KanbanViewSnapshot"], None]


@dataclass(frozen=True)
class KanbanBoardSummary:
    """Wire-ready summary of one board in the catalog."""

    board_key: str
    source_kind: Literal["local", "backlog_md"]
    name: str
    read_only: bool
    origin: Literal["local_db", "config", "workspace"]


@dataclass(frozen=True)
class KanbanCapabilitiesView:
    """Wire-ready capability flags for the active board."""

    can_manage_columns: bool = True
    can_edit_due_date: bool = True
    can_edit_assignees: bool = False
    can_edit_milestone: bool = False
    can_reorder_cards: bool = True
    can_delete_cards: bool = True
    can_add_checklist_items: bool = True
    read_only: bool = False

    @classmethod
    def from_domain(cls, caps: BoardCapabilities) -> KanbanCapabilitiesView:
        return cls(
            can_manage_columns=bool(caps.can_manage_columns),
            can_edit_due_date=bool(caps.can_edit_due_date),
            can_edit_assignees=bool(caps.can_edit_assignees),
            can_edit_milestone=bool(caps.can_edit_milestone),
            can_reorder_cards=bool(caps.can_reorder_cards),
            can_delete_cards=bool(caps.can_delete_cards),
            can_add_checklist_items=bool(caps.can_add_checklist_items),
            read_only=bool(caps.read_only),
        )


@dataclass(frozen=True)
class KanbanChecklistItemSummary:
    """One checklist / acceptance-criteria item on the selected card."""

    checklist_id: str
    checklist_name: str
    item_id: str
    text: str
    checked: bool


@dataclass(frozen=True)
class KanbanCardSummary:
    """Compact card row rendered inside a Kanban column."""

    card_id: str
    display_id: str
    title: str
    status: str
    priority: str
    due_date: str
    labels: tuple[str, ...]
    assignees: tuple[str, ...]
    milestone: str
    checklist_done: int
    checklist_total: int
    details_loaded: bool


@dataclass(frozen=True)
class KanbanCardDetail:
    """Full card details rendered inside the Kanban inspector pane."""

    card_id: str
    display_id: str
    title: str
    status: str
    description: str
    priority: str
    due_date: str
    labels: tuple[str, ...]
    assignees: tuple[str, ...]
    milestone: str
    checklist_done: int
    checklist_total: int
    checklists: tuple[KanbanChecklistItemSummary, ...]
    updated_at: str
    details_loaded: bool


@dataclass(frozen=True)
class KanbanColumnSummary:
    """One visible board column with filtered cards and unfiltered count."""

    status: str
    list_id: str
    total_count: int
    visible_count: int
    cards: tuple[KanbanCardSummary, ...]


@dataclass(frozen=True)
class KanbanActionDescriptor:
    """Capability- and selection-aware action descriptor for inline toolbars."""

    action_id: str
    label: str
    enabled: bool
    reason: str = ""


@dataclass(frozen=True)
class KanbanViewSnapshot:
    """Immutable point-in-time read model for the Kanban destination."""

    revision: int
    boards: tuple[KanbanBoardSummary, ...]
    active_board_key: str
    board_name: str
    source_kind: str
    has_board: bool
    capabilities: KanbanCapabilitiesView
    filter_text: str
    filter_priority: str
    filter_label: str
    available_priorities: tuple[str, ...]
    available_labels: tuple[str, ...]
    status_line: str
    parse_warnings: tuple[str, ...]
    columns: tuple[KanbanColumnSummary, ...]
    selected_column: str
    selected_card_id: str
    selected_card: KanbanCardDetail | None
    actions: tuple[KanbanActionDescriptor, ...]


@dataclass(frozen=True)
class KanbanCommandResult:
    """Structured outcome of one Kanban host command."""

    action: str
    accepted: bool
    revision: int
    status: Literal["ok", "declined", "error"]
    message: str
    severity: Literal["information", "warning", "error"]
    snapshot: KanbanViewSnapshot | None = None
    reason: str = ""


def _board_key_for_snapshot(snapshot: BoardSnapshot | None) -> str:
    if snapshot is None:
        return ""
    if snapshot.board_ref is not None:
        return snapshot.board_ref.board_key
    if snapshot.board_id is not None:
        return f"local:{snapshot.board_id}"
    return ""


def _match_status_name(statuses: tuple[str, ...], target: str) -> str | None:
    if target in statuses:
        return target
    folded = target.casefold()
    for status in statuses:
        if status.casefold() == folded:
            return status
    return None


def _card_to_summary(card: CardView) -> KanbanCardSummary:
    return KanbanCardSummary(
        card_id=card.id,
        display_id=card.display_id,
        title=card.title,
        status=card.status,
        priority=card.priority or "",
        due_date=card.due_date or "",
        labels=tuple(card.labels),
        assignees=tuple(card.assignees),
        milestone=card.milestone or "",
        checklist_done=max(0, int(card.checklist_done)),
        checklist_total=max(0, int(card.checklist_total)),
        details_loaded=bool(card.details_loaded),
    )


def _card_to_detail(card: CardView) -> KanbanCardDetail:
    return KanbanCardDetail(
        card_id=card.id,
        display_id=card.display_id,
        title=card.title,
        status=card.status,
        description=card.description or "",
        priority=card.priority or "",
        due_date=card.due_date or "",
        labels=tuple(card.labels),
        assignees=tuple(card.assignees),
        milestone=card.milestone or "",
        checklist_done=max(0, int(card.checklist_done)),
        checklist_total=max(0, int(card.checklist_total)),
        checklists=tuple(
            KanbanChecklistItemSummary(
                checklist_id=str(item.checklist_id),
                checklist_name=str(item.checklist_name),
                item_id=str(item.item_id),
                text=str(item.text),
                checked=bool(item.checked),
            )
            for item in card.checklists
        ),
        updated_at=card.updated_at or "",
        details_loaded=bool(card.details_loaded),
    )


def _build_actions(
    *,
    has_catalog: bool,
    has_board: bool,
    caps: BoardCapabilities,
    statuses: tuple[str, ...],
    selected: CardView | None,
    visible_cards_in_selected_col: tuple[CardView, ...],
) -> tuple[KanbanActionDescriptor, ...]:
    ro_reason = "Board is read-only."
    no_card_reason = "Select a card first."
    no_board_reason = "No board loaded."

    if not has_catalog and not has_board:
        new_enabled, new_reason = False, _NO_CATALOG_HINT
    elif caps.read_only:
        new_enabled, new_reason = False, ro_reason
    elif has_board and not statuses:
        new_enabled, new_reason = False, "Board has no columns configured."
    else:
        new_enabled, new_reason = True, ""

    edit_enabled = has_board and not caps.read_only and selected is not None
    edit_reason = (
        ""
        if edit_enabled
        else (
            ro_reason
            if caps.read_only
            else (no_board_reason if not has_board else no_card_reason)
        )
    )

    col_index: int | None = None
    if selected is not None:
        try:
            col_index = statuses.index(selected.status)
        except ValueError:
            col_index = None

    move_left_enabled = (
        has_board
        and not caps.read_only
        and selected is not None
        and col_index is not None
        and col_index > 0
    )
    move_left_reason = (
        ""
        if move_left_enabled
        else (
            ro_reason
            if caps.read_only
            else (
                no_board_reason
                if not has_board
                else (
                    no_card_reason
                    if selected is None
                    else "Card is already in the first column."
                )
            )
        )
    )

    move_right_enabled = (
        has_board
        and not caps.read_only
        and selected is not None
        and col_index is not None
        and col_index + 1 < len(statuses)
    )
    move_right_reason = (
        ""
        if move_right_enabled
        else (
            ro_reason
            if caps.read_only
            else (
                no_board_reason
                if not has_board
                else (
                    no_card_reason
                    if selected is None
                    else "Card is already in the last column."
                )
            )
        )
    )

    vis_ids = [c.id for c in visible_cards_in_selected_col]
    vis_idx = vis_ids.index(selected.id) if (selected and selected.id in vis_ids) else -1

    reorder_up_enabled = (
        has_board
        and not caps.read_only
        and caps.can_reorder_cards
        and selected is not None
        and vis_idx > 0
    )
    reorder_up_reason = (
        ""
        if reorder_up_enabled
        else (
            ro_reason
            if caps.read_only
            else (
                no_board_reason
                if not has_board
                else (
                    "Reordering is unsupported on this board."
                    if not caps.can_reorder_cards
                    else (
                        no_card_reason
                        if selected is None
                        else "Card is already at the top of the column."
                    )
                )
            )
        )
    )

    reorder_down_enabled = (
        has_board
        and not caps.read_only
        and caps.can_reorder_cards
        and selected is not None
        and 0 <= vis_idx < len(vis_ids) - 1
    )
    reorder_down_reason = (
        ""
        if reorder_down_enabled
        else (
            ro_reason
            if caps.read_only
            else (
                no_board_reason
                if not has_board
                else (
                    "Reordering is unsupported on this board."
                    if not caps.can_reorder_cards
                    else (
                        no_card_reason
                        if selected is None
                        else "Card is already at the bottom of the column."
                    )
                )
            )
        )
    )

    archive_enabled = has_board and not caps.read_only and selected is not None
    archive_reason = (
        ""
        if archive_enabled
        else (
            ro_reason
            if caps.read_only
            else (no_board_reason if not has_board else no_card_reason)
        )
    )

    delete_enabled = (
        has_board
        and not caps.read_only
        and caps.can_delete_cards
        and selected is not None
    )
    delete_reason = (
        ""
        if delete_enabled
        else (
            ro_reason
            if caps.read_only
            else (
                no_board_reason
                if not has_board
                else (
                    "Deleting cards is unsupported on this board."
                    if not caps.can_delete_cards
                    else no_card_reason
                )
            )
        )
    )

    return (
        KanbanActionDescriptor(
            action_id="new_card",
            label="New card",
            enabled=new_enabled,
            reason=new_reason,
        ),
        KanbanActionDescriptor(
            action_id="edit_card",
            label="Edit",
            enabled=edit_enabled,
            reason=edit_reason,
        ),
        KanbanActionDescriptor(
            action_id="move_left",
            label="Move ←",
            enabled=move_left_enabled,
            reason=move_left_reason,
        ),
        KanbanActionDescriptor(
            action_id="move_right",
            label="Move →",
            enabled=move_right_enabled,
            reason=move_right_reason,
        ),
        KanbanActionDescriptor(
            action_id="reorder_up",
            label="Reorder ↑",
            enabled=reorder_up_enabled,
            reason=reorder_up_reason,
        ),
        KanbanActionDescriptor(
            action_id="reorder_down",
            label="Reorder ↓",
            enabled=reorder_down_enabled,
            reason=reorder_down_reason,
        ),
        KanbanActionDescriptor(
            action_id="archive_card",
            label="Archive",
            enabled=archive_enabled,
            reason=archive_reason,
        ),
        KanbanActionDescriptor(
            action_id="delete_card",
            label="Delete",
            enabled=delete_enabled,
            reason=delete_reason,
        ),
        KanbanActionDescriptor(
            action_id="refresh",
            label="Refresh",
            enabled=True,
            reason="",
        ),
    )


class KanbanViewService:
    """App-free host service for the Kanban (`F9`) destination."""

    def __init__(
        self,
        catalog: KanbanBoardCatalog | None = None,
        *,
        snapshot_loader: KanbanSnapshotLoader | None = None,
        boards_loader: KanbanBoardsLoader | None = None,
    ) -> None:
        self._catalog = catalog
        self._snapshot_loader = snapshot_loader
        self._boards_loader = boards_loader
        self._revision: int = 0
        self._loaded: bool = False
        self._boards: tuple[BoardRef, ...] = ()
        self._active_board_key: str = ""
        self._active_board_ref: BoardRef | None = None
        self._raw_snapshot: BoardSnapshot | None = None
        self._visible_snapshot: BoardSnapshot | None = None
        self._filter_state: FilterState = FilterState()
        self._selection: SelectionState = SelectionState()
        self._status_override: str = ""
        self._observed_fingerprints: dict[tuple[str, str], tuple[int, int]] = {}
        self._mutation_lock = asyncio.Lock()
        self._listeners: list[KanbanChangeListener] = []

    @classmethod
    def from_local_service(cls, local_service: Any) -> KanbanViewService:
        """Build a standalone ``KanbanViewService`` over one ``LocalKanbanService``."""
        cfg: dict[str, dict[str, Any]] = {}

        def _save(section: str, key: str, value: Any) -> bool:
            cfg.setdefault(section, {})[key] = (
                list(value) if isinstance(value, list) else value
            )
            return True

        catalog = KanbanBoardCatalog(
            local_service=local_service,
            app_config_getter=lambda: cfg,
            config_reader=lambda section: cfg.get(section, {}),
            config_saver=_save,
        )
        return cls(catalog=catalog)

    @property
    def revision(self) -> int:
        return self._revision

    @property
    def active_board_key(self) -> str:
        return self._active_board_key

    @property
    def filter_state(self) -> FilterState:
        return self._filter_state

    @property
    def selection(self) -> SelectionState:
        return self._selection

    def subscribe(self, listener: KanbanChangeListener) -> Callable[[], None]:
        """Subscribe to view snapshots emitted on state transitions."""
        self._listeners.append(listener)

        def _unsubscribe() -> None:
            try:
                self._listeners.remove(listener)
            except ValueError:
                pass

        return _unsubscribe

    def _notify(self, snapshot: KanbanViewSnapshot) -> None:
        for listener in tuple(self._listeners):
            try:
                listener(snapshot)
            except Exception:  # noqa: BLE001 — listener fault must not break service
                continue

    # -- internal loading & projection ----------------------------------------

    async def _load_boards_and_snapshot_locked(
        self,
        *,
        requested_board_key: str | None = None,
    ) -> tuple[tuple[BoardRef, ...], BoardSnapshot, str]:
        """Load boards list and active ``BoardSnapshot``; returns ``(boards, snap, note)``."""
        if self._snapshot_loader is not None:
            snap = await self._snapshot_loader()
            if self._boards_loader is not None:
                boards = tuple(await self._boards_loader())
            elif snap.board_ref is not None:
                boards = (snap.board_ref,)
            else:
                boards = ()
            return boards, snap, ""

        catalog = self._catalog
        if catalog is None:
            return (
                (),
                BoardSnapshot(
                    board_id=None,
                    board_name="Kanban",
                    statuses=(),
                    columns={},
                ),
                _NO_CATALOG_HINT,
            )

        boards = tuple(await catalog.list_boards(allow_lazy_local_skip=True))
        note = ""
        target_key = (
            requested_board_key
            if requested_board_key is not None
            else self._active_board_key
        )
        if not target_key:
            target_key = await asyncio.to_thread(catalog.get_last_board_key)

        board_ref: BoardRef | None = None
        if target_key:
            for candidate in boards:
                if candidate.board_key == target_key:
                    board_ref = candidate
                    break
            if board_ref is None:
                board_ref = await catalog.resolve_board(
                    target_key, allow_lazy_local_skip=True
                )
            if board_ref is None and requested_board_key:
                note = f"Kanban board not found: {requested_board_key}"

        if board_ref is None:
            if boards:
                board_ref = boards[0]
            else:
                first_fn = getattr(catalog, "first_default_board", None)
                if callable(first_fn):
                    board_ref = await first_fn(allow_lazy_local_skip=True)
            if board_ref is None:
                self._active_board_key = ""
                self._active_board_ref = None
                return (
                    boards,
                    BoardSnapshot(
                        board_id=None,
                        board_name="Kanban",
                        statuses=(),
                        columns={},
                    ),
                    note,
                )

        self._active_board_key = board_ref.board_key
        self._active_board_ref = board_ref
        loaded = await catalog.load_snapshot(board_ref)
        if loaded.board_ref is None:
            loaded = replace(loaded, board_ref=board_ref)
        return boards, loaded, note

    async def _ensure_selected_card_detail_locked(self) -> None:
        """Lazily load full details and capture Backlog.md fingerprint for selected card."""
        if self._visible_snapshot is None or self._catalog is None:
            return
        selected = find_card_by_id(self._visible_snapshot, self._selection.card_id)
        if selected is None:
            return
        board_ref = self._current_board_ref()
        if board_ref is None:
            return
        if not selected.details_loaded:
            try:
                detailed = await self._catalog.load_card_detail(board_ref, selected.id)
            except Exception:  # noqa: BLE001 — lazy detail load is best-effort
                detailed = None
            if detailed is not None:
                if self._raw_snapshot is not None:
                    self._raw_snapshot = replace_card_in_snapshot(
                        self._raw_snapshot, detailed
                    )
                if self._visible_snapshot is not None:
                    self._visible_snapshot = replace_card_in_snapshot(
                        self._visible_snapshot, detailed
                    )
                selected = detailed
        if board_ref.source_kind == "backlog_md":
            key = (board_ref.board_key, selected.id)
            if key not in self._observed_fingerprints:
                try:
                    adapter = self._catalog.adapter_for(board_ref)
                    get_fp = getattr(adapter, "get_card_fingerprint", None)
                    if callable(get_fp):
                        fp = await asyncio.to_thread(get_fp, selected.id)
                        if isinstance(fp, tuple) and len(fp) == 2:
                            self._observed_fingerprints[key] = (int(fp[0]), int(fp[1]))
                except Exception:  # noqa: BLE001 — best-effort fingerprint capture
                    pass

    async def _ensure_loaded_locked(self) -> None:
        """Ensure initial load, detail hydration, revision bump, and notification."""
        if self._loaded:
            return
        boards, loaded, note = await self._load_boards_and_snapshot_locked()
        self._apply_loaded_snapshot_locked(boards, loaded, status_override=note)
        await self._ensure_selected_card_detail_locked()
        self._bump_and_project_locked()

    def _current_board_ref(self) -> BoardRef | None:
        if self._raw_snapshot is not None and self._raw_snapshot.board_ref is not None:
            return self._raw_snapshot.board_ref
        return self._active_board_ref

    def _apply_loaded_snapshot_locked(
        self,
        boards: tuple[BoardRef, ...],
        snapshot: BoardSnapshot,
        *,
        reselect_card_id: str | None = None,
        nav_column: str | None = None,
        nav_card_id: str | None = None,
        status_override: str = "",
    ) -> None:
        prev_key = _board_key_for_snapshot(self._raw_snapshot)
        new_key = _board_key_for_snapshot(snapshot)
        board_changed = bool(prev_key and new_key and prev_key != new_key)

        self._boards = boards
        # Reloading a snapshot invalidates previously observed file fingerprints.
        self._observed_fingerprints.clear()
        if snapshot.board_ref is not None:
            self._active_board_key = snapshot.board_ref.board_key
            self._active_board_ref = snapshot.board_ref
        elif snapshot.board_id is not None:
            self._active_board_key = f"local:{snapshot.board_id}"
            self._active_board_ref = None
        else:
            self._active_board_key = ""
            self._active_board_ref = None

        if board_changed:
            self._selection = SelectionState()

        previous = (
            self._visible_snapshot
            if (self._visible_snapshot is not None and not board_changed)
            else snapshot
        )
        self._raw_snapshot = snapshot
        self._visible_snapshot = filter_snapshot(snapshot, self._filter_state)
        if board_changed:
            previous = self._visible_snapshot

        if nav_card_id or nav_column:
            self._apply_nav_selection_locked(nav_card_id=nav_card_id, nav_column=nav_column)
        elif reselect_card_id is not None:
            self._selection = select_after_refresh(
                previous,
                self._visible_snapshot,
                SelectionState(
                    card_id=reselect_card_id,
                    status=self._selection.status,
                    row=self._selection.row,
                ),
            )
        else:
            self._selection = select_after_refresh(
                previous, self._visible_snapshot, self._selection
            )

        self._status_override = status_override
        self._loaded = True

    def _apply_nav_selection_locked(
        self, *, nav_card_id: str | None, nav_column: str | None
    ) -> None:
        visible = self._visible_snapshot
        if visible is None:
            self._selection = SelectionState()
            return
        if nav_card_id:
            for status in visible.statuses:
                for row, card in enumerate(visible.columns.get(status, ())):
                    if card.id == nav_card_id:
                        self._selection = SelectionState(
                            card_id=card.id, status=status, row=row
                        )
                        return
        if nav_column:
            matched = _match_status_name(visible.statuses, nav_column)
            if matched is not None:
                cards = visible.columns.get(matched, ())
                if cards:
                    self._selection = SelectionState(
                        card_id=cards[0].id, status=matched, row=0
                    )
                else:
                    self._selection = SelectionState(
                        card_id=None, status=matched, row=0
                    )
                return
        self._selection = select_after_refresh(visible, visible, self._selection)

    def _project_snapshot_locked(self) -> KanbanViewSnapshot:
        full = self._raw_snapshot
        visible = self._visible_snapshot
        boards_view = tuple(
            KanbanBoardSummary(
                board_key=ref.board_key,
                source_kind=ref.source_kind,
                name=ref.name,
                read_only=bool(ref.read_only),
                origin=ref.origin,
            )
            for ref in self._boards
        )

        has_board = bool(
            full is not None and (full.board_id is not None or full.board_ref is not None)
        )
        if not has_board or full is None or visible is None:
            status_line = (
                self._status_override
                or (_NO_CATALOG_HINT if self._catalog is None and self._snapshot_loader is None else _NO_BOARDS_HINT)
            )
            caps = (
                full.capabilities
                if full is not None
                else BoardCapabilities.local_default()
            )
            actions = _build_actions(
                has_catalog=self._catalog is not None,
                has_board=False,
                caps=caps,
                statuses=(),
                selected=None,
                visible_cards_in_selected_col=(),
            )
            return KanbanViewSnapshot(
                revision=self._revision,
                boards=boards_view,
                active_board_key="",
                board_name=full.board_name if full is not None else "Kanban",
                source_kind="none",
                has_board=False,
                capabilities=KanbanCapabilitiesView.from_domain(caps),
                filter_text=self._filter_state.text,
                filter_priority=self._filter_state.priority,
                filter_label=self._filter_state.label,
                available_priorities=tuple(
                    full.available_priorities
                    if full is not None
                    else ("low", "medium", "high", "urgent")
                ),
                available_labels=tuple(full.available_labels if full is not None else ()),
                status_line=status_line,
                parse_warnings=tuple(full.parse_warnings if full is not None else ()),
                columns=(),
                selected_column="",
                selected_card_id="",
                selected_card=None,
                actions=actions,
            )

        columns_view: list[KanbanColumnSummary] = []
        total_visible = 0
        total_all = 0
        for status in visible.statuses:
            vis_cards = visible.columns.get(status, ())
            all_cards = full.columns.get(status, ())
            total_visible += len(vis_cards)
            total_all += len(all_cards)
            raw_list_id = full.column_ids.get(status)
            if raw_list_id is None and status in full.list_ids:
                raw_list_id = str(full.list_ids[status])
            columns_view.append(
                KanbanColumnSummary(
                    status=status,
                    list_id=str(raw_list_id) if raw_list_id is not None else "",
                    total_count=len(all_cards),
                    visible_count=len(vis_cards),
                    cards=tuple(_card_to_summary(card) for card in vis_cards),
                )
            )

        selected = find_card_by_id(visible, self._selection.card_id)
        selected_column = self._selection.status or (
            selected.status if selected is not None else ""
        )
        if selected_column and selected_column not in visible.statuses:
            selected_column = ""
        selected_card_id = selected.id if selected is not None else ""
        selected_card_detail = _card_to_detail(selected) if selected is not None else None
        vis_col_cards = (
            visible.columns.get(selected.status, ()) if selected is not None else ()
        )

        source_kind = (
            full.board_ref.source_kind if full.board_ref is not None else "local"
        )
        has_filter = bool(
            self._filter_state.text.strip()
            or self._filter_state.priority.strip()
            or self._filter_state.label.strip()
        )
        ro_suffix = " · Read-only" if full.capabilities.read_only else ""
        if self._status_override:
            status_line = self._status_override
        elif has_filter:
            status_line = (
                f"{full.board_name} · {total_visible}/{total_all} cards matching filter"
                f" · {len(visible.statuses)} columns{ro_suffix}"
            )
        else:
            status_line = (
                f"{full.board_name} · {total_all} cards"
                f" · {len(visible.statuses)} columns{ro_suffix}"
            )

        actions = _build_actions(
            has_catalog=self._catalog is not None,
            has_board=True,
            caps=full.capabilities,
            statuses=visible.statuses,
            selected=selected,
            visible_cards_in_selected_col=vis_col_cards,
        )

        return KanbanViewSnapshot(
            revision=self._revision,
            boards=boards_view,
            active_board_key=self._active_board_key,
            board_name=full.board_name,
            source_kind=source_kind,
            has_board=True,
            capabilities=KanbanCapabilitiesView.from_domain(full.capabilities),
            filter_text=self._filter_state.text,
            filter_priority=self._filter_state.priority,
            filter_label=self._filter_state.label,
            available_priorities=tuple(full.available_priorities),
            available_labels=tuple(full.available_labels),
            status_line=status_line,
            parse_warnings=tuple(full.parse_warnings),
            columns=tuple(columns_view),
            selected_column=selected_column,
            selected_card_id=selected_card_id,
            selected_card=selected_card_detail,
            actions=actions,
        )

    def _bump_and_project_locked(self) -> KanbanViewSnapshot:
        self._revision += 1
        snap = self._project_snapshot_locked()
        self._notify(snap)
        return snap

    def changed_event_payload(
        self, snapshot: KanbanViewSnapshot | None = None
    ) -> dict[str, Any]:
        """Build a bounded, control-free ``kanban.changed`` payload."""
        snap = snapshot if snapshot is not None else self._project_snapshot_locked()
        visible_card_count = min(
            sum(col.visible_count for col in snap.columns), 1_000_000
        )
        clean_key = "".join(
            ch
            for ch in snap.active_board_key
            if not (ord(ch) < 0x20 or ord(ch) == 0x7F or 0x80 <= ord(ch) <= 0x9F)
        )[:1024]
        return {
            "revision": snap.revision,
            "active_board_key": clean_key,
            "board_count": min(len(snap.boards), 128),
            "column_count": min(len(snap.columns), 32),
            "visible_card_count": visible_card_count,
            "read_only": snap.capabilities.read_only,
        }

    # -- public read & command API --------------------------------------------

    async def snapshot(self, *, refresh: bool = False) -> KanbanViewSnapshot:
        """Return the current ``KanbanViewSnapshot``, loading or refreshing if needed."""
        async with self._mutation_lock:
            if not self._loaded or refresh:
                boards, loaded, note = await self._load_boards_and_snapshot_locked()
                self._apply_loaded_snapshot_locked(
                    boards, loaded, status_override=note
                )
                await self._ensure_selected_card_detail_locked()
                return self._bump_and_project_locked()
            return self._project_snapshot_locked()

    async def refresh(self) -> KanbanCommandResult:
        """Explicitly reload boards and the active board snapshot."""
        snap = await self.snapshot(refresh=True)
        return KanbanCommandResult(
            action="refresh",
            accepted=True,
            revision=snap.revision,
            status="ok",
            message=f"Refreshed {snap.board_name}.",
            severity="information",
            snapshot=snap,
        )

    async def select_board(self, board_key: str) -> KanbanCommandResult:
        """Switch the active board by ``board_key`` and persist ``last_board_key``."""
        cleaned = str(board_key or "").strip()
        if not cleaned:
            snap = await self.snapshot()
            return KanbanCommandResult(
                action="select_board",
                accepted=False,
                revision=snap.revision,
                status="declined",
                message="Board key is required.",
                severity="warning",
                snapshot=snap,
                reason="empty_board_key",
            )
        async with self._mutation_lock:
            await self._ensure_loaded_locked()
            if self._catalog is None and self._snapshot_loader is None:
                snap = self._project_snapshot_locked()
                return KanbanCommandResult(
                    action="select_board",
                    accepted=False,
                    revision=snap.revision,
                    status="declined",
                    message=_NO_CATALOG_HINT,
                    severity="warning",
                    snapshot=snap,
                    reason="catalog_unavailable",
                )
            resolved_key = cleaned
            resolved_ref: BoardRef | None = None
            if self._catalog is not None:
                resolved_ref = await self._catalog.resolve_board(
                    cleaned, allow_lazy_local_skip=True
                )
                if resolved_ref is None:
                    snap = self._project_snapshot_locked()
                    return KanbanCommandResult(
                        action="select_board",
                        accepted=False,
                        revision=snap.revision,
                        status="declined",
                        message="Kanban board not found.",
                        severity="warning",
                        snapshot=snap,
                        reason="board_not_found",
                    )
                resolved_key = resolved_ref.board_key
            else:
                known_keys = {b.board_key for b in self._boards}
                if self._active_board_key:
                    known_keys.add(self._active_board_key)
                if cleaned not in known_keys:
                    snap = self._project_snapshot_locked()
                    return KanbanCommandResult(
                        action="select_board",
                        accepted=False,
                        revision=snap.revision,
                        status="declined",
                        message="Kanban board not found.",
                        severity="warning",
                        snapshot=snap,
                        reason="board_not_found",
                    )

            try:
                boards, loaded, note = await self._load_boards_and_snapshot_locked(
                    requested_board_key=resolved_key
                )
            except Exception:  # noqa: BLE001 — preserve prior board state on load failure
                snap = self._project_snapshot_locked()
                return KanbanCommandResult(
                    action="select_board",
                    accepted=False,
                    revision=snap.revision,
                    status="error",
                    message="Failed to load selected Kanban board.",
                    severity="error",
                    snapshot=snap,
                    reason="load_failed",
                )

            if resolved_key != self._active_board_key:
                self._filter_state = FilterState()
            if self._catalog is not None and resolved_ref is not None:
                try:
                    await asyncio.to_thread(
                        self._catalog.set_last_board_key, resolved_ref.board_key
                    )
                except Exception:  # noqa: BLE001 — best-effort preference save
                    pass
            self._apply_loaded_snapshot_locked(boards, loaded, status_override=note)
            await self._ensure_selected_card_detail_locked()
            snap = self._bump_and_project_locked()
            return KanbanCommandResult(
                action="select_board",
                accepted=True,
                revision=snap.revision,
                status="ok",
                message=f"Switched to {snap.board_name}.",
                severity="information",
                snapshot=snap,
            )

    async def apply_nav_context(
        self,
        *,
        board_key: str = "",
        column: str = "",
        card_id: str = "",
    ) -> KanbanCommandResult:
        """Apply deep-link targets (``board_key``, ``column``, ``card_id``)."""
        clean_board = str(board_key or "").strip()
        clean_col = str(column or "").strip()
        clean_card = str(card_id or "").strip()
        async with self._mutation_lock:
            await self._ensure_loaded_locked()
            resolved_key: str | None = None
            if clean_board:
                if self._catalog is not None:
                    resolved = await self._catalog.resolve_board(
                        clean_board, allow_lazy_local_skip=True
                    )
                    if resolved is None:
                        snap = self._project_snapshot_locked()
                        return KanbanCommandResult(
                            action="apply_nav_context",
                            accepted=False,
                            revision=snap.revision,
                            status="declined",
                            message="Kanban board not found.",
                            severity="warning",
                            snapshot=snap,
                            reason="board_not_found",
                        )
                    resolved_key = resolved.board_key
                else:
                    known_keys = {b.board_key for b in self._boards}
                    if self._active_board_key:
                        known_keys.add(self._active_board_key)
                    if clean_board not in known_keys:
                        snap = self._project_snapshot_locked()
                        return KanbanCommandResult(
                            action="apply_nav_context",
                            accepted=False,
                            revision=snap.revision,
                            status="declined",
                            message="Kanban board not found.",
                            severity="warning",
                            snapshot=snap,
                            reason="board_not_found",
                        )
                    resolved_key = clean_board

            try:
                boards, loaded, note = await self._load_boards_and_snapshot_locked(
                    requested_board_key=resolved_key
                )
            except Exception:  # noqa: BLE001
                snap = self._project_snapshot_locked()
                return KanbanCommandResult(
                    action="apply_nav_context",
                    accepted=False,
                    revision=snap.revision,
                    status="error",
                    message="Failed to load Kanban board for navigation.",
                    severity="error",
                    snapshot=snap,
                    reason="load_failed",
                )

            if resolved_key and resolved_key != self._active_board_key:
                self._filter_state = FilterState()
            if clean_card:
                self._filter_state = FilterState()
            self._apply_loaded_snapshot_locked(
                boards,
                loaded,
                nav_column=clean_col or None,
                nav_card_id=clean_card or None,
                status_override=note,
            )
            await self._ensure_selected_card_detail_locked()
            snap = self._bump_and_project_locked()
            return KanbanCommandResult(
                action="apply_nav_context",
                accepted=True,
                revision=snap.revision,
                status="ok",
                message=f"Opened {snap.board_name}.",
                severity="information",
                snapshot=snap,
            )

    async def set_filter(
        self,
        *,
        text: str | None = None,
        priority: str | None = None,
        label: str | None = None,
    ) -> KanbanCommandResult:
        """Update one or more active filter criteria and recompute selection."""
        async with self._mutation_lock:
            await self._ensure_loaded_locked()
            self._filter_state = FilterState(
                text=self._filter_state.text if text is None else text,
                priority=(
                    self._filter_state.priority
                    if priority is None
                    else priority.strip()
                ),
                label=self._filter_state.label if label is None else label.strip(),
            )
            if self._raw_snapshot is not None:
                previous = self._visible_snapshot or self._raw_snapshot
                self._visible_snapshot = filter_snapshot(
                    self._raw_snapshot, self._filter_state
                )
                self._selection = select_after_refresh(
                    previous, self._visible_snapshot, self._selection
                )
                self._status_override = ""
                await self._ensure_selected_card_detail_locked()
            snap = self._bump_and_project_locked()
            return KanbanCommandResult(
                action="set_filter",
                accepted=True,
                revision=snap.revision,
                status="ok",
                message="Updated Kanban filter.",
                severity="information",
                snapshot=snap,
            )

    async def clear_filters(self) -> KanbanCommandResult:
        """Clear text, priority, and label filters."""
        result = await self.set_filter(text="", priority="", label="")
        return replace(result, action="clear_filters", message="Cleared Kanban filters.")

    async def select_card(self, card_id: str) -> KanbanCommandResult:
        """Select ``card_id`` in the visible board and load full details if needed."""
        target = str(card_id or "").strip()
        async with self._mutation_lock:
            await self._ensure_loaded_locked()
            visible = self._visible_snapshot
            if visible is None or not target:
                snap = self._project_snapshot_locked()
                return KanbanCommandResult(
                    action="select_card",
                    accepted=False,
                    revision=snap.revision,
                    status="declined",
                    message="Card not found on active board.",
                    severity="warning",
                    snapshot=snap,
                    reason="card_not_found",
                )
            for status in visible.statuses:
                for row, card in enumerate(visible.columns.get(status, ())):
                    if card.id == target:
                        self._selection = SelectionState(
                            card_id=card.id, status=status, row=row
                        )
                        self._status_override = ""
                        await self._ensure_selected_card_detail_locked()
                        snap = self._bump_and_project_locked()
                        return KanbanCommandResult(
                            action="select_card",
                            accepted=True,
                            revision=snap.revision,
                            status="ok",
                            message=f"Selected {card.display_id}.",
                            severity="information",
                            snapshot=snap,
                        )
            snap = self._project_snapshot_locked()
            return KanbanCommandResult(
                action="select_card",
                accepted=False,
                revision=snap.revision,
                status="declined",
                message=f"Card {target} is not visible on the active board.",
                severity="warning",
                snapshot=snap,
                reason="card_not_found",
            )

    async def move_selection(self, direction: str) -> KanbanCommandResult:
        """Move cursor ``left``, ``right``, ``up``, or ``down`` across cards."""
        if direction not in VALID_KANBAN_DIRECTIONS_SET:
            snap = await self.snapshot()
            return KanbanCommandResult(
                action="move_selection",
                accepted=False,
                revision=snap.revision,
                status="declined",
                message=f"Unsupported selection direction: {direction}",
                severity="warning",
                snapshot=snap,
                reason="invalid_direction",
            )
        async with self._mutation_lock:
            await self._ensure_loaded_locked()
            visible = self._visible_snapshot
            if visible is None or not visible.statuses:
                snap = self._project_snapshot_locked()
                return KanbanCommandResult(
                    action="move_selection",
                    accepted=False,
                    revision=snap.revision,
                    status="declined",
                    message="No columns available.",
                    severity="warning",
                    snapshot=snap,
                    reason="no_columns",
                )
            if direction in ("left", "right"):
                delta = -1 if direction == "left" else 1
                next_sel = next_column_selection(visible, self._selection, delta)
            else:
                delta = -1 if direction == "up" else 1
                next_sel = moved_row_selection(visible, self._selection, delta)

            if next_sel is None or next_sel == self._selection:
                snap = self._project_snapshot_locked()
                return KanbanCommandResult(
                    action="move_selection",
                    accepted=True,
                    revision=snap.revision,
                    status="ok",
                    message="Selection unchanged.",
                    severity="information",
                    snapshot=snap,
                )
            self._selection = next_sel
            self._status_override = ""
            await self._ensure_selected_card_detail_locked()
            snap = self._bump_and_project_locked()
            return KanbanCommandResult(
                action="move_selection",
                accepted=True,
                revision=snap.revision,
                status="ok",
                message=f"Moved selection {direction}.",
                severity="information",
                snapshot=snap,
            )

    async def bootstrap_board(self) -> KanbanCommandResult:
        """Create the default local ``Personal`` board (To Do / Doing / Done)."""
        async with self._mutation_lock:
            if self._catalog is None:
                snap = self._project_snapshot_locked()
                return KanbanCommandResult(
                    action="bootstrap_board",
                    accepted=False,
                    revision=snap.revision,
                    status="declined",
                    message=_NO_CATALOG_HINT,
                    severity="warning",
                    snapshot=snap,
                    reason="catalog_unavailable",
                )
            try:
                created = await self._catalog.local_adapter.create_board(
                    DEFAULT_LOCAL_BOARD_NAME,
                    columns=DEFAULT_LOCAL_COLUMNS,
                )
                self._filter_state = FilterState()
                self._active_board_key = created.board_key
                self._active_board_ref = created
                try:
                    await asyncio.to_thread(
                        self._catalog.set_last_board_key, created.board_key
                    )
                except Exception:  # noqa: BLE001
                    pass
                boards, loaded, note = await self._load_boards_and_snapshot_locked(
                    requested_board_key=created.board_key
                )
                self._apply_loaded_snapshot_locked(
                    boards, loaded, status_override=note
                )
                snap = self._bump_and_project_locked()
                return KanbanCommandResult(
                    action="bootstrap_board",
                    accepted=True,
                    revision=snap.revision,
                    status="ok",
                    message=f"Created board {created.name}.",
                    severity="information",
                    snapshot=snap,
                )
            except Exception:  # noqa: BLE001 — avoid leaking local paths in wire messages
                snap = self._project_snapshot_locked()
                return KanbanCommandResult(
                    action="bootstrap_board",
                    accepted=False,
                    revision=snap.revision,
                    status="error",
                    message="Failed to create default Kanban board.",
                    severity="error",
                    snapshot=snap,
                    reason="mutation_failed",
                )

    def _require_writable_board_locked(
        self, action: str
    ) -> tuple[BoardRef, BoardSnapshot, Any] | KanbanCommandResult:
        if self._catalog is None:
            snap = self._project_snapshot_locked()
            return KanbanCommandResult(
                action=action,
                accepted=False,
                revision=snap.revision,
                status="declined",
                message=_NO_CATALOG_HINT,
                severity="warning",
                snapshot=snap,
                reason="catalog_unavailable",
            )
        raw = self._raw_snapshot
        board_ref = self._current_board_ref()
        if raw is None or board_ref is None:
            snap = self._project_snapshot_locked()
            return KanbanCommandResult(
                action=action,
                accepted=False,
                revision=snap.revision,
                status="declined",
                message="No active Kanban board loaded.",
                severity="warning",
                snapshot=snap,
                reason="no_active_board",
            )
        if raw.capabilities.read_only or board_ref.read_only:
            snap = self._project_snapshot_locked()
            return KanbanCommandResult(
                action=action,
                accepted=False,
                revision=snap.revision,
                status="declined",
                message=f"Board {raw.board_name} is read-only.",
                severity="warning",
                snapshot=snap,
                reason="board_read_only",
            )
        return board_ref, raw, self._catalog.adapter_for(board_ref)

    async def _finish_mutation_locked(
        self,
        action: str,
        message: str,
        *,
        reselect_card_id: str | None = None,
    ) -> KanbanCommandResult:
        boards, loaded, note = await self._load_boards_and_snapshot_locked()
        self._apply_loaded_snapshot_locked(
            boards,
            loaded,
            reselect_card_id=reselect_card_id,
            status_override=note,
        )
        await self._ensure_selected_card_detail_locked()
        snap = self._bump_and_project_locked()
        return KanbanCommandResult(
            action=action,
            accepted=True,
            revision=snap.revision,
            status="ok",
            message=message,
            severity="information",
            snapshot=snap,
        )

    async def _handle_mutation_error_locked(
        self, action: str, exc: Exception
    ) -> KanbanCommandResult:
        if isinstance(exc, StaleCardConflictError):
            boards, loaded, note = await self._load_boards_and_snapshot_locked()
            self._apply_loaded_snapshot_locked(boards, loaded, status_override=note)
            await self._ensure_selected_card_detail_locked()
            snap = self._bump_and_project_locked()
            return KanbanCommandResult(
                action=action,
                accepted=False,
                revision=snap.revision,
                status="declined",
                message="Card changed on disk — reloaded latest version.",
                severity="warning",
                snapshot=snap,
                reason="stale_card_conflict",
            )
        if isinstance(exc, ReadOnlyBoardError):
            snap = self._project_snapshot_locked()
            return KanbanCommandResult(
                action=action,
                accepted=False,
                revision=snap.revision,
                status="declined",
                message="Board is read-only.",
                severity="warning",
                snapshot=snap,
                reason="board_read_only",
            )
        snap = self._project_snapshot_locked()
        return KanbanCommandResult(
            action=action,
            accepted=False,
            revision=snap.revision,
            status="error",
            message="Kanban change failed.",
            severity="error",
            snapshot=snap,
            reason="mutation_failed",
        )

    async def create_card(
        self,
        *,
        title: str,
        status: str | None = None,
        description: str = "",
        priority: str | None = None,
        due_date: str | None = None,
        labels: Sequence[str] = (),
        assignees: Sequence[str] = (),
        milestone: str | None = None,
    ) -> KanbanCommandResult:
        """Create a new card on the active board."""
        clean_title = str(title or "").strip()
        async with self._mutation_lock:
            await self._ensure_loaded_locked()
            if not clean_title:
                snap = self._project_snapshot_locked()
                return KanbanCommandResult(
                    action="create_card",
                    accepted=False,
                    revision=snap.revision,
                    status="declined",
                    message="Card title cannot be empty.",
                    severity="warning",
                    snapshot=snap,
                    reason="empty_title",
                )
            guard = self._require_writable_board_locked("create_card")
            if isinstance(guard, KanbanCommandResult):
                return guard
            board_ref, raw, adapter = guard
            target_status = (
                status.strip()
                if isinstance(status, str) and status.strip()
                else (self._selection.status or (raw.statuses[0] if raw.statuses else ""))
            )
            matched_status = _match_status_name(raw.statuses, target_status)
            if matched_status is None:
                snap = self._project_snapshot_locked()
                return KanbanCommandResult(
                    action="create_card",
                    accepted=False,
                    revision=snap.revision,
                    status="declined",
                    message="Target column does not exist on this board.",
                    severity="warning",
                    snapshot=snap,
                    reason="unknown_column",
                )
            payload = CardCreatePayload(
                title=clean_title,
                status=matched_status,
                description=description,
                priority=priority.strip() if isinstance(priority, str) and priority.strip() else None,
                due_date=due_date.strip() if isinstance(due_date, str) and due_date.strip() else None,
                labels=tuple(item.strip() for item in labels if str(item).strip()),
                assignees=tuple(item.strip() for item in assignees if str(item).strip()),
                milestone=milestone.strip() if isinstance(milestone, str) and milestone.strip() else None,
            )
            try:
                created = await adapter.create_card(board_ref, payload)
            except Exception as exc:  # noqa: BLE001
                return await self._handle_mutation_error_locked("create_card", exc)
            return await self._finish_mutation_locked(
                "create_card",
                f"Created {created.display_id}: {created.title}.",
                reselect_card_id=created.id,
            )

    async def update_card(
        self,
        card_id: str,
        *,
        title: str | None = None,
        status: str | None = None,
        description: str | None = None,
        priority: str | None = None,
        due_date: str | None = None,
        labels: Sequence[str] | None = None,
        assignees: Sequence[str] | None = None,
        milestone: str | None = None,
        clear_priority: bool = False,
        clear_due_date: bool = False,
        clear_milestone: bool = False,
    ) -> KanbanCommandResult:
        """Apply partial edits to ``card_id`` on the active board."""
        target_id = str(card_id or "").strip()
        async with self._mutation_lock:
            await self._ensure_loaded_locked()
            guard = self._require_writable_board_locked("update_card")
            if isinstance(guard, KanbanCommandResult):
                return guard
            board_ref, raw, adapter = guard
            existing = find_card_by_id(raw, target_id)
            if existing is None:
                snap = self._project_snapshot_locked()
                return KanbanCommandResult(
                    action="update_card",
                    accepted=False,
                    revision=snap.revision,
                    status="declined",
                    message=f"Card {target_id} not found.",
                    severity="warning",
                    snapshot=snap,
                    reason="card_not_found",
                )
            clean_title: str | None = None
            if title is not None:
                clean_title = title.strip()
                if not clean_title:
                    snap = self._project_snapshot_locked()
                    return KanbanCommandResult(
                        action="update_card",
                        accepted=False,
                        revision=snap.revision,
                        status="declined",
                        message="Card title cannot be empty.",
                        severity="warning",
                        snapshot=snap,
                        reason="empty_title",
                    )
            matched_status: str | None = None
            if status is not None:
                matched_status = _match_status_name(raw.statuses, status.strip())
                if matched_status is None:
                    snap = self._project_snapshot_locked()
                    return KanbanCommandResult(
                        action="update_card",
                        accepted=False,
                        revision=snap.revision,
                        status="declined",
                        message=f"Unknown column: {status}",
                        severity="warning",
                        snapshot=snap,
                        reason="unknown_column",
                    )
            expected_fp: tuple[int, int] | None = None
            if board_ref.source_kind == "backlog_md":
                fp_key = (board_ref.board_key, existing.id)
                expected_fp = self._observed_fingerprints.get(fp_key)
                if expected_fp is None:
                    get_fp = getattr(adapter, "get_card_fingerprint", None)
                    if callable(get_fp):
                        try:
                            fp = await asyncio.to_thread(get_fp, existing.id)
                            if isinstance(fp, tuple) and len(fp) == 2:
                                expected_fp = (int(fp[0]), int(fp[1]))
                        except Exception as exc:  # noqa: BLE001
                            return await self._handle_mutation_error_locked(
                                "update_card", exc
                            )
            payload = CardUpdatePayload(
                title=clean_title,
                status=matched_status,
                description=description,
                priority=priority.strip() if isinstance(priority, str) and priority.strip() else None,
                due_date=due_date.strip() if isinstance(due_date, str) and due_date.strip() else None,
                labels=(
                    tuple(item.strip() for item in labels if str(item).strip())
                    if labels is not None
                    else None
                ),
                assignees=(
                    tuple(item.strip() for item in assignees if str(item).strip())
                    if assignees is not None
                    else None
                ),
                milestone=milestone.strip() if isinstance(milestone, str) and milestone.strip() else None,
                clear_priority=clear_priority,
                clear_due_date=clear_due_date,
                clear_milestone=clear_milestone,
                expected_fingerprint=expected_fp,
            )
            try:
                updated = await adapter.update_card(board_ref, existing.id, payload)
            except Exception as exc:  # noqa: BLE001
                return await self._handle_mutation_error_locked("update_card", exc)
            return await self._finish_mutation_locked(
                "update_card",
                f"Updated {updated.display_id}.",
                reselect_card_id=updated.id,
            )

    async def move_card(self, card_id: str, target_status: str) -> KanbanCommandResult:
        """Move ``card_id`` into ``target_status``."""
        target_id = str(card_id or "").strip()
        async with self._mutation_lock:
            await self._ensure_loaded_locked()
            guard = self._require_writable_board_locked("move_card")
            if isinstance(guard, KanbanCommandResult):
                return guard
            board_ref, raw, adapter = guard
            existing = find_card_by_id(raw, target_id)
            if existing is None:
                snap = self._project_snapshot_locked()
                return KanbanCommandResult(
                    action="move_card",
                    accepted=False,
                    revision=snap.revision,
                    status="declined",
                    message=f"Card {target_id} not found.",
                    severity="warning",
                    snapshot=snap,
                    reason="card_not_found",
                )
            matched = _match_status_name(raw.statuses, str(target_status or "").strip())
            if matched is None:
                snap = self._project_snapshot_locked()
                return KanbanCommandResult(
                    action="move_card",
                    accepted=False,
                    revision=snap.revision,
                    status="declined",
                    message=f"Unknown column: {target_status}",
                    severity="warning",
                    snapshot=snap,
                    reason="unknown_column",
                )
            if matched == existing.status:
                snap = self._project_snapshot_locked()
                return KanbanCommandResult(
                    action="move_card",
                    accepted=True,
                    revision=snap.revision,
                    status="ok",
                    message=f"{existing.display_id} is already in {matched}.",
                    severity="information",
                    snapshot=snap,
                )
            try:
                moved = await adapter.move_card(board_ref, existing.id, matched)
            except Exception as exc:  # noqa: BLE001
                return await self._handle_mutation_error_locked("move_card", exc)
            return await self._finish_mutation_locked(
                "move_card",
                f"Moved {moved.display_id} to {matched}.",
                reselect_card_id=moved.id,
            )

    async def move_card_relative(self, card_id: str, delta: int) -> KanbanCommandResult:
        """Move ``card_id`` one column left (``-1``) or right (``+1``)."""
        if delta not in (-1, 1):
            snap = await self.snapshot()
            return KanbanCommandResult(
                action="move_card_relative",
                accepted=False,
                revision=snap.revision,
                status="declined",
                message="Relative column delta must be -1 or 1.",
                severity="warning",
                snapshot=snap,
                reason="invalid_delta",
            )
        target_id = str(card_id or "").strip()
        async with self._mutation_lock:
            await self._ensure_loaded_locked()
            guard = self._require_writable_board_locked("move_card_relative")
            if isinstance(guard, KanbanCommandResult):
                return guard
            board_ref, raw, adapter = guard
            existing = find_card_by_id(raw, target_id)
            if existing is None:
                snap = self._project_snapshot_locked()
                return KanbanCommandResult(
                    action="move_card_relative",
                    accepted=False,
                    revision=snap.revision,
                    status="declined",
                    message=f"Card {target_id} not found.",
                    severity="warning",
                    snapshot=snap,
                    reason="card_not_found",
                )
            try:
                col_idx = raw.statuses.index(existing.status)
            except ValueError:
                col_idx = -1
            next_idx = col_idx + delta
            if col_idx < 0 or next_idx < 0 or next_idx >= len(raw.statuses):
                snap = self._project_snapshot_locked()
                return KanbanCommandResult(
                    action="move_card_relative",
                    accepted=False,
                    revision=snap.revision,
                    status="declined",
                    message="No adjacent column in that direction.",
                    severity="warning",
                    snapshot=snap,
                    reason="at_column_boundary",
                )
            target_status = raw.statuses[next_idx]
            try:
                moved = await adapter.move_card(board_ref, existing.id, target_status)
            except Exception as exc:  # noqa: BLE001
                return await self._handle_mutation_error_locked(
                    "move_card_relative", exc
                )
            return await self._finish_mutation_locked(
                "move_card_relative",
                f"Moved {moved.display_id} to {target_status}.",
                reselect_card_id=moved.id,
            )

    async def reorder_card(self, card_id: str, delta: int) -> KanbanCommandResult:
        """Reorder ``card_id`` one slot up (``-1``) or down (``+1``) in its column."""
        if delta not in (-1, 1):
            snap = await self.snapshot()
            return KanbanCommandResult(
                action="reorder_card",
                accepted=False,
                revision=snap.revision,
                status="declined",
                message="Reorder delta must be -1 or 1.",
                severity="warning",
                snapshot=snap,
                reason="invalid_delta",
            )
        target_id = str(card_id or "").strip()
        async with self._mutation_lock:
            await self._ensure_loaded_locked()
            guard = self._require_writable_board_locked("reorder_card")
            if isinstance(guard, KanbanCommandResult):
                return guard
            board_ref, raw, adapter = guard
            if not raw.capabilities.can_reorder_cards:
                snap = self._project_snapshot_locked()
                return KanbanCommandResult(
                    action="reorder_card",
                    accepted=False,
                    revision=snap.revision,
                    status="declined",
                    message="Reordering cards is unsupported on this board.",
                    severity="warning",
                    snapshot=snap,
                    reason="unsupported_capability",
                )
            visible = self._visible_snapshot or raw
            existing = find_card_by_id(visible, target_id)
            if existing is None:
                snap = self._project_snapshot_locked()
                return KanbanCommandResult(
                    action="reorder_card",
                    accepted=False,
                    revision=snap.revision,
                    status="declined",
                    message=f"Card {target_id} is not visible in the active board.",
                    severity="warning",
                    snapshot=snap,
                    reason="card_not_found",
                )
            visible_ids = [c.id for c in visible.columns.get(existing.status, ())]
            vis_idx = visible_ids.index(existing.id)
            vis_target = vis_idx + delta
            if vis_target < 0 or vis_target >= len(visible_ids):
                snap = self._project_snapshot_locked()
                return KanbanCommandResult(
                    action="reorder_card",
                    accepted=False,
                    revision=snap.revision,
                    status="declined",
                    message="Card is already at the column boundary.",
                    severity="warning",
                    snapshot=snap,
                    reason="at_row_boundary",
                )
            neighbor_id = visible_ids[vis_target]
            full_ids = [c.id for c in raw.columns.get(existing.status, ())]
            if existing.id not in full_ids or neighbor_id not in full_ids:
                snap = self._project_snapshot_locked()
                return KanbanCommandResult(
                    action="reorder_card",
                    accepted=False,
                    revision=snap.revision,
                    status="declined",
                    message="Card state changed; refresh and retry.",
                    severity="warning",
                    snapshot=snap,
                    reason="card_not_found",
                )
            full_ids.remove(existing.id)
            neighbor_pos = full_ids.index(neighbor_id)
            insert_pos = neighbor_pos if delta < 0 else neighbor_pos + 1
            full_ids.insert(insert_pos, existing.id)
            try:
                await adapter.reorder_cards(board_ref, existing.status, full_ids)
            except Exception as exc:  # noqa: BLE001
                return await self._handle_mutation_error_locked("reorder_card", exc)
            return await self._finish_mutation_locked(
                "reorder_card",
                f"Reordered {existing.display_id}.",
                reselect_card_id=existing.id,
            )

    async def toggle_checklist_item(
        self,
        card_id: str,
        checklist_id: str,
        item_id: str,
        checked: bool,
    ) -> KanbanCommandResult:
        """Toggle one checklist / AC item on ``card_id``."""
        target_id = str(card_id or "").strip()
        async with self._mutation_lock:
            await self._ensure_loaded_locked()
            guard = self._require_writable_board_locked("toggle_checklist_item")
            if isinstance(guard, KanbanCommandResult):
                return guard
            board_ref, raw, adapter = guard
            existing = find_card_by_id(raw, target_id)
            if existing is None:
                snap = self._project_snapshot_locked()
                return KanbanCommandResult(
                    action="toggle_checklist_item",
                    accepted=False,
                    revision=snap.revision,
                    status="declined",
                    message=f"Card {target_id} not found.",
                    severity="warning",
                    snapshot=snap,
                    reason="card_not_found",
                )
            try:
                updated = await adapter.toggle_checklist_item(
                    board_ref, existing.id, checklist_id, item_id, bool(checked)
                )
            except Exception as exc:  # noqa: BLE001
                return await self._handle_mutation_error_locked(
                    "toggle_checklist_item", exc
                )
            return await self._finish_mutation_locked(
                "toggle_checklist_item",
                f"Updated checklist on {updated.display_id}.",
                reselect_card_id=updated.id,
            )

    async def add_checklist_item(
        self,
        card_id: str,
        text: str,
        *,
        checklist_id: str | None = None,
    ) -> KanbanCommandResult:
        """Append one checklist / AC item to ``card_id``."""
        target_id = str(card_id or "").strip()
        clean_text = str(text or "").strip()
        async with self._mutation_lock:
            await self._ensure_loaded_locked()
            if not clean_text:
                snap = self._project_snapshot_locked()
                return KanbanCommandResult(
                    action="add_checklist_item",
                    accepted=False,
                    revision=snap.revision,
                    status="declined",
                    message="Checklist item text cannot be empty.",
                    severity="warning",
                    snapshot=snap,
                    reason="empty_text",
                )
            guard = self._require_writable_board_locked("add_checklist_item")
            if isinstance(guard, KanbanCommandResult):
                return guard
            board_ref, raw, adapter = guard
            if not raw.capabilities.can_add_checklist_items:
                snap = self._project_snapshot_locked()
                return KanbanCommandResult(
                    action="add_checklist_item",
                    accepted=False,
                    revision=snap.revision,
                    status="declined",
                    message="Adding checklist items is unsupported on this board.",
                    severity="warning",
                    snapshot=snap,
                    reason="unsupported_capability",
                )
            existing = find_card_by_id(raw, target_id)
            if existing is None:
                snap = self._project_snapshot_locked()
                return KanbanCommandResult(
                    action="add_checklist_item",
                    accepted=False,
                    revision=snap.revision,
                    status="declined",
                    message=f"Card {target_id} not found.",
                    severity="warning",
                    snapshot=snap,
                    reason="card_not_found",
                )
            try:
                updated = await adapter.add_checklist_item(
                    board_ref,
                    existing.id,
                    clean_text,
                    checklist_id=checklist_id or None,
                )
            except Exception as exc:  # noqa: BLE001
                return await self._handle_mutation_error_locked(
                    "add_checklist_item", exc
                )
            return await self._finish_mutation_locked(
                "add_checklist_item",
                f"Added checklist item to {updated.display_id}.",
                reselect_card_id=updated.id,
            )

    async def archive_card(self, card_id: str) -> KanbanCommandResult:
        """Archive ``card_id`` out of the active board."""
        target_id = str(card_id or "").strip()
        async with self._mutation_lock:
            await self._ensure_loaded_locked()
            guard = self._require_writable_board_locked("archive_card")
            if isinstance(guard, KanbanCommandResult):
                return guard
            board_ref, raw, adapter = guard
            existing = find_card_by_id(raw, target_id)
            if existing is None:
                snap = self._project_snapshot_locked()
                return KanbanCommandResult(
                    action="archive_card",
                    accepted=False,
                    revision=snap.revision,
                    status="declined",
                    message=f"Card {target_id} not found.",
                    severity="warning",
                    snapshot=snap,
                    reason="card_not_found",
                )
            try:
                await adapter.archive_card(board_ref, existing.id)
            except Exception as exc:  # noqa: BLE001
                return await self._handle_mutation_error_locked("archive_card", exc)
            return await self._finish_mutation_locked(
                "archive_card",
                f"Archived {existing.display_id}.",
            )

    async def delete_card(self, card_id: str) -> KanbanCommandResult:
        """Permanently delete ``card_id`` when supported by board capabilities."""
        target_id = str(card_id or "").strip()
        async with self._mutation_lock:
            await self._ensure_loaded_locked()
            guard = self._require_writable_board_locked("delete_card")
            if isinstance(guard, KanbanCommandResult):
                return guard
            board_ref, raw, adapter = guard
            if not raw.capabilities.can_delete_cards:
                snap = self._project_snapshot_locked()
                return KanbanCommandResult(
                    action="delete_card",
                    accepted=False,
                    revision=snap.revision,
                    status="declined",
                    message="Deleting cards is unsupported on this board.",
                    severity="warning",
                    snapshot=snap,
                    reason="unsupported_capability",
                )
            existing = find_card_by_id(raw, target_id)
            if existing is None:
                snap = self._project_snapshot_locked()
                return KanbanCommandResult(
                    action="delete_card",
                    accepted=False,
                    revision=snap.revision,
                    status="declined",
                    message=f"Card {target_id} not found.",
                    severity="warning",
                    snapshot=snap,
                    reason="card_not_found",
                )
            try:
                await adapter.delete_card(board_ref, existing.id)
            except Exception as exc:  # noqa: BLE001
                return await self._handle_mutation_error_locked("delete_card", exc)
            return await self._finish_mutation_locked(
                "delete_card",
                f"Deleted {existing.display_id}.",
            )


__all__ = [
    "KanbanActionDescriptor",
    "KanbanBoardSummary",
    "KanbanBoardsLoader",
    "KanbanCapabilitiesView",
    "KanbanCardDetail",
    "KanbanCardSummary",
    "KanbanChangeListener",
    "KanbanChecklistItemSummary",
    "KanbanColumnSummary",
    "KanbanCommandResult",
    "KanbanSnapshotLoader",
    "KanbanViewService",
    "KanbanViewSnapshot",
    "VALID_KANBAN_DIRECTIONS",
    "VALID_KANBAN_DIRECTIONS_SET",
    "VALID_KANBAN_ORIGINS_SET",
    "VALID_KANBAN_SOURCE_KINDS_SET",
]
