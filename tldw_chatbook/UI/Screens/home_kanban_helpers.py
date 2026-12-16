"""Lazily-imported Kanban column helpers for ``HomeScreen``.

Kept outside ``home_screen.py`` so Home's module-import payload stays under the
ADR-097 preimport LOC budget until the Kanban widget actually refreshes or
opens its picker.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from loguru import logger

from tldw_chatbook.config import (
    get_cli_setting as _default_get_cli_setting,
    save_setting_to_cli_config as _default_save_setting_to_cli_config,
)
from tldw_chatbook.Home.home_kanban_state import (
    HomeKanbanCardSummary,
    HomeKanbanColumnState,
    HomeKanbanPreferences,
    coerce_home_kanban_preferences,
    pick_default_column_name,
    serialize_home_kanban_preferences,
)

_HOME_KANBAN_BACKLOG_KEY_PREFIX = "backlog_md:"
_HOME_KANBAN_UNCONFIGURED_MESSAGE = (
    "No Kanban board yet — open Kanban (F9) or click Select."
)
_HOME_KANBAN_BOARD_UNAVAILABLE_MESSAGE = (
    "Selected board is unavailable — click Select to choose another."
)
_HOME_KANBAN_COLUMN_UNAVAILABLE_MESSAGE = (
    "Selected column is unavailable — click Select to choose another."
)


def card_view_to_home_summary(card: Any) -> HomeKanbanCardSummary:
    """Project a Kanban CardView duck-type into a lightweight Home card summary."""
    card_id = str(getattr(card, "id", "") or "")
    display_id = str(getattr(card, "display_id", "") or card_id)
    return HomeKanbanCardSummary(
        card_id=card_id,
        display_id=display_id,
        title=str(getattr(card, "title", "") or ""),
        priority=getattr(card, "priority", None),
        due_date=getattr(card, "due_date", None),
        checklist_done=int(getattr(card, "checklist_done", 0) or 0),
        checklist_total=int(getattr(card, "checklist_total", 0) or 0),
    )


def match_kanban_board(boards: Sequence[Any], board_key: str) -> Any | None:
    """Resolve ``board_key`` against a pre-fetched board list without extra I/O."""
    cleaned = str(board_key or "").strip()
    if not cleaned:
        return None
    for board in boards:
        if getattr(board, "board_key", "") == cleaned:
            return board
    if cleaned.startswith(_HOME_KANBAN_BACKLOG_KEY_PREFIX):
        raw_root = cleaned[len(_HOME_KANBAN_BACKLOG_KEY_PREFIX) :].strip()
        if raw_root:
            try:
                normalized = (
                    f"{_HOME_KANBAN_BACKLOG_KEY_PREFIX}"
                    f"{Path(raw_root).expanduser().resolve()}"
                )
            except (OSError, RuntimeError, ValueError):
                normalized = ""
            if normalized:
                for board in boards:
                    if getattr(board, "board_key", "") == normalized:
                        return board
    return None


def match_kanban_column(statuses: Sequence[str], column_name: str) -> str | None:
    """Find ``column_name`` in ``statuses`` (exact match first, then casefold)."""
    cleaned = str(column_name or "").strip()
    if not cleaned:
        return None
    for status in statuses:
        if status == cleaned:
            return status
    folded = cleaned.casefold()
    for status in statuses:
        if isinstance(status, str) and status.strip().casefold() == folded:
            return status
    return None


def format_home_kanban_board_option_label(board: Any) -> str:
    """Build a human-readable picker label distinguishing board sources."""
    name = str(getattr(board, "name", "") or getattr(board, "board_key", "") or "Board")
    source_kind = str(getattr(board, "source_kind", "") or "")
    read_only = bool(getattr(board, "read_only", False))
    if source_kind == "backlog_md":
        suffix = "Backlog.md, read-only" if read_only else "Backlog.md"
        return f"{name} ({suffix})"
    if source_kind == "local":
        return f"{name} (Local)"
    return name


def read_home_kanban_preferences(
    screen: Any,
    *,
    get_cli_setting: Callable[..., Any] = _default_get_cli_setting,
) -> HomeKanbanPreferences:
    """Read persisted ``[home.kanban_widget].selection`` (Home C4 contract)."""
    try:
        app_config = screen.app_instance.app_config
    except AttributeError:
        app_config = None
    raw = None
    if isinstance(app_config, Mapping):
        home_config = app_config.get("home")
        if isinstance(home_config, Mapping):
            kanban_widget = home_config.get("kanban_widget")
            if isinstance(kanban_widget, Mapping):
                raw = kanban_widget.get("selection")
    if not isinstance(raw, Mapping):
        try:
            cli_kanban_widget = get_cli_setting("home.kanban_widget")
        except Exception:
            cli_kanban_widget = None
        if isinstance(cli_kanban_widget, Mapping):
            raw = cli_kanban_widget.get("selection")
    return coerce_home_kanban_preferences(raw)


def save_home_kanban_preferences_worker(
    screen: Any,
    serialized: dict[str, Any],
    *,
    save_setting_to_cli_config: Callable[..., Any] = _default_save_setting_to_cli_config,
) -> None:
    """Persist Home Kanban selection off-thread, then mirror and refresh."""
    try:
        saved = save_setting_to_cli_config(
            "home.kanban_widget", "selection", serialized
        )
    except Exception as exc:
        logger.warning(f"Failed to persist [home.kanban_widget].selection: {exc}")
        saved = False
    if saved is False:
        try:
            screen.app.call_from_thread(
                screen.app_instance.notify,
                "Could not save Home Kanban widget selection.",
                severity="warning",
            )
        except Exception:
            pass
        return
    try:
        screen.app.call_from_thread(
            screen._on_home_kanban_preferences_saved, dict(serialized)
        )
    except Exception:
        pass


def mirror_saved_home_kanban_preferences(
    screen: Any, serialized: dict[str, Any]
) -> None:
    """Mirror persisted Kanban selection into ``app_config`` and refresh."""
    try:
        app_config = screen.app_instance.app_config
    except AttributeError:
        app_config = None
    if isinstance(app_config, dict):
        home_config = app_config.get("home")
        if not isinstance(home_config, dict):
            home_config = {}
            app_config["home"] = home_config
        kanban_widget = home_config.get("kanban_widget")
        if not isinstance(kanban_widget, dict):
            kanban_widget = {}
            home_config["kanban_widget"] = kanban_widget
        kanban_widget["selection"] = dict(serialized)
    if screen.is_mounted:
        screen._refresh_home_kanban_widget()


def get_home_kanban_catalog(screen: Any) -> Any | None:
    """Lazily resolve ``app_instance.kanban_board_catalog`` without eager import."""
    try:
        return screen.app_instance.kanban_board_catalog
    except AttributeError:
        return None
    except Exception as exc:
        logger.debug(f"Home Kanban catalog resolution failed: {exc}")
        return None


def sync_home_kanban_widget_state(
    screen: Any, state: HomeKanbanColumnState
) -> None:
    """Sync ``#home-kanban-widget`` if ``screen`` is mounted and active."""
    if not screen._is_active_home_screen():
        return
    from tldw_chatbook.Widgets.Home.home_kanban_widget import (
        HomeKanbanColumnWidget,
    )

    try:
        screen.query_one("#home-kanban-widget", HomeKanbanColumnWidget).sync_state(
            state
        )
    except Exception:
        pass


async def load_home_kanban_column_state(
    catalog: Any,
    board_ref: Any,
    prefs: HomeKanbanPreferences,
) -> HomeKanbanColumnState:
    """Load one column preview (fast path when supported) or full snapshot."""
    board_key = str(getattr(board_ref, "board_key", "") or "")
    board_name = str(getattr(board_ref, "name", "") or board_key)
    source_kind = str(getattr(board_ref, "source_kind", "") or "")
    read_only = bool(getattr(board_ref, "read_only", False))

    adapter = None
    adapter_for = getattr(catalog, "adapter_for", None)
    if callable(adapter_for):
        try:
            adapter = adapter_for(board_ref)
        except Exception:
            adapter = None
    preview_fn = getattr(adapter, "load_column_preview", None)

    resolved_column = ""
    total_count = 0
    raw_cards: Sequence[Any] = ()
    used_fast_path = False

    if prefs.column_name and callable(preview_fn):
        preview_col, preview_total, preview_cards = await preview_fn(
            board_ref, prefs.column_name, limit=prefs.max_items
        )
        if preview_total > 0:
            resolved_column = str(preview_col or prefs.column_name)
            total_count = int(preview_total)
            raw_cards = tuple(preview_cards)
            used_fast_path = True

    if not used_fast_path:
        snapshot = await catalog.load_snapshot(board_ref)
        board_name = str(getattr(snapshot, "board_name", "") or board_name)
        statuses = tuple(getattr(snapshot, "statuses", ()) or ())
        if prefs.column_name:
            matched = match_kanban_column(statuses, prefs.column_name)
            if matched is None:
                return HomeKanbanColumnState(
                    status="unavailable",
                    board_key=board_key,
                    board_name=board_name,
                    source_kind=source_kind,
                    read_only=read_only,
                    column_name=prefs.column_name,
                    message=_HOME_KANBAN_COLUMN_UNAVAILABLE_MESSAGE,
                )
            resolved_column = matched
        else:
            resolved_column = pick_default_column_name(statuses)
            if not resolved_column:
                return HomeKanbanColumnState(
                    status="empty",
                    board_key=board_key,
                    board_name=board_name,
                    source_kind=source_kind,
                    read_only=read_only,
                    column_name="",
                    total_count=0,
                    cards=(),
                    message="This board has no columns yet.",
                )
        columns_map = getattr(snapshot, "columns", None) or {}
        column_cards = tuple(columns_map.get(resolved_column, ()) or ())
        total_count = len(column_cards)
        raw_cards = column_cards[: prefs.max_items]

    summaries = tuple(card_view_to_home_summary(card) for card in raw_cards)
    return HomeKanbanColumnState(
        status="ready" if summaries else "empty",
        board_key=board_key,
        board_name=board_name,
        source_kind=source_kind,
        read_only=read_only,
        column_name=resolved_column,
        total_count=total_count,
        cards=summaries,
    )


async def refresh_home_kanban_widget(screen: Any) -> None:
    """Load the configured (or auto-defaulted) Kanban column for ``HomeScreen``."""
    try:
        test_input = screen.app_instance._home_dashboard_test_input
    except AttributeError:
        test_input = None
    if test_input is not None:
        return
    if screen.is_mounted and not screen._is_active_home_screen():
        return

    catalog = screen._get_home_kanban_catalog()
    if catalog is None:
        screen._sync_home_kanban_widget_state(
            HomeKanbanColumnState(
                status="unconfigured",
                message=_HOME_KANBAN_UNCONFIGURED_MESSAGE,
            )
        )
        return

    prefs = screen._home_kanban_preferences()
    target_board: Any | None = None
    try:
        if prefs.board_key:
            resolve_fn = getattr(catalog, "resolve_board", None)
            if callable(resolve_fn):
                target_board = await resolve_fn(
                    prefs.board_key, allow_lazy_local_skip=True
                )
            else:
                boards = await catalog.list_boards(allow_lazy_local_skip=True)
                target_board = match_kanban_board(boards, prefs.board_key)
        else:
            first_fn = getattr(catalog, "first_default_board", None)
            if callable(first_fn):
                target_board = await first_fn(allow_lazy_local_skip=True)
            else:
                boards = await catalog.list_boards(allow_lazy_local_skip=True)
                target_board = boards[0] if boards else None
    except Exception as exc:
        logger.debug(f"Home Kanban board resolution failed: {exc}")
        screen._sync_home_kanban_widget_state(
            HomeKanbanColumnState(
                status="unavailable",
                board_key=prefs.board_key,
                column_name=prefs.column_name,
                message="Kanban boards are currently unavailable.",
            )
        )
        return

    if not screen._is_active_home_screen():
        return

    if target_board is None:
        if prefs.board_key:
            screen._sync_home_kanban_widget_state(
                HomeKanbanColumnState(
                    status="unavailable",
                    board_key=prefs.board_key,
                    column_name=prefs.column_name,
                    message=_HOME_KANBAN_BOARD_UNAVAILABLE_MESSAGE,
                )
            )
        else:
            screen._sync_home_kanban_widget_state(
                HomeKanbanColumnState(
                    status="unconfigured",
                    message=_HOME_KANBAN_UNCONFIGURED_MESSAGE,
                )
            )
        return

    try:
        state = await screen._load_home_kanban_column_state(
            catalog, target_board, prefs
        )
    except Exception as exc:
        logger.debug(f"Home Kanban column load failed: {exc}")
        state = HomeKanbanColumnState(
            status="unavailable",
            board_key=str(getattr(target_board, "board_key", "") or ""),
            board_name=str(getattr(target_board, "name", "") or ""),
            source_kind=str(getattr(target_board, "source_kind", "") or ""),
            read_only=bool(getattr(target_board, "read_only", False)),
            column_name=prefs.column_name,
            message=_HOME_KANBAN_BOARD_UNAVAILABLE_MESSAGE,
        )

    screen._sync_home_kanban_widget_state(state)


async def open_home_kanban_picker(screen: Any) -> None:
    """Load available boards off-thread and open ``HomeKanbanPickerModal``."""
    from tldw_chatbook.Widgets.Home.home_kanban_widget import (
        HomeKanbanBoardOption,
        HomeKanbanPickerModal,
    )

    catalog = screen._get_home_kanban_catalog()
    boards: list[Any] = []
    if catalog is not None:
        try:
            boards = await catalog.list_boards(allow_lazy_local_skip=True)
        except Exception as exc:
            logger.debug(f"Home Kanban picker board listing failed: {exc}")
            boards = []
    if not screen._is_active_home_screen():
        return

    boards_by_key = {
        str(getattr(board, "board_key", "")): board
        for board in boards
        if getattr(board, "board_key", "")
    }
    options = tuple(
        HomeKanbanBoardOption(
            board_key=str(getattr(board, "board_key", "")),
            label=format_home_kanban_board_option_label(board),
        )
        for board in boards
        if getattr(board, "board_key", "")
    )

    async def _load_columns(board_key: str) -> tuple[str, ...]:
        if catalog is None:
            return ()
        board_ref = boards_by_key.get(board_key)
        if board_ref is None:
            resolve_fn = getattr(catalog, "resolve_board", None)
            if callable(resolve_fn):
                board_ref = await resolve_fn(board_key, allow_lazy_local_skip=True)
        if board_ref is None:
            return ()
        snapshot = await catalog.load_snapshot(board_ref)
        return tuple(getattr(snapshot, "statuses", ()) or ())

    modal = HomeKanbanPickerModal(
        boards=options,
        current=screen._home_kanban_preferences(),
        load_columns=_load_columns,
    )
    screen.app.push_screen(modal, callback=screen._on_home_kanban_picker_dismissed)


def handle_home_kanban_picker_dismissed(
    screen: Any, result: HomeKanbanPreferences | None
) -> None:
    if result is None:
        return
    serialized = serialize_home_kanban_preferences(result)
    screen._save_home_kanban_preferences(serialized)
