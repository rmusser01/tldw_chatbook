"""Local SQLite Kanban adapter implementing ``KanbanBoardSource`` (ADR-383).

Wraps ``LocalKanbanService`` lazily without importing ``tldw_api.kanban_schemas``
or ``Kanban_Interop.__init__`` at module import time (ADR-097 / TASK-21107) and
without creating the SQLite file on disk before real use (TASK-21105).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from .board_models import (
    BoardCapabilities,
    BoardRef,
    BoardSnapshot,
    CardView,
    ChecklistItemView,
)

from .board_source import (
    CardCreatePayload,
    CardUpdatePayload,
    ReadOnlyBoardError,
)

DEFAULT_LOCAL_BOARD_NAME = "Personal"
DEFAULT_LOCAL_COLUMNS = ("To Do", "Doing", "Done")
LOCAL_PRIORITIES = ("low", "medium", "high", "urgent")
DEFAULT_LABEL_COLOR = "blue"

_LOCAL_BOARD_KEY_PREFIX = "local:"
_DEFAULT_CHECKLIST_NAME = "Checklist"


def _parse_board_id(board_ref: BoardRef) -> int:
    """Extract the integer local board id from a ``BoardRef``."""
    if board_ref.source_kind != "local":
        raise ValueError(
            f"LocalKanbanBoardAdapter cannot handle source_kind={board_ref.source_kind!r}"
        )
    raw = board_ref.board_key
    if raw.startswith(_LOCAL_BOARD_KEY_PREFIX):
        raw = raw[len(_LOCAL_BOARD_KEY_PREFIX) :]
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid local board_key: {board_ref.board_key!r}") from exc


def _parse_int_id(value: str | int, entity: str) -> int:
    """Parse an integer entity id from a string or int."""
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid local {entity} id: {value!r}") from exc


def _require_writable(board_ref: BoardRef) -> None:
    """Refuse mutations on read-only board references."""
    if board_ref.read_only:
        raise ReadOnlyBoardError(f"Board {board_ref.name!r} is read-only")


def _disambiguate_columns(
    board_lists: Sequence[dict[str, Any]],
) -> tuple[list[tuple[str, int]], dict[str, int], dict[int, str], dict[str, str]]:
    """Map ordered store lists onto unique display column names.

    Preserves the exact ``KanbanBoardScreen._default_snapshot_loader`` contract:
    literal names (including ones already shaped like ``"Done (2)"``) are
    reserved first so suffixed duplicates never collide with them.
    """
    ordered_lists = sorted(
        board_lists,
        key=lambda item: (
            item.get("position") if item.get("position") is not None else 0,
            int(item["id"]),
        ),
    )
    literal_names = {
        str(item.get("name") or f"List {int(item['id'])}") for item in ordered_lists
    }
    ordered_columns: list[tuple[str, int]] = []
    list_ids: dict[str, int] = {}
    status_by_list_id: dict[int, str] = {}
    column_ids: dict[str, str] = {}
    for board_list in ordered_lists:
        list_id = int(board_list["id"])
        name = str(board_list.get("name") or f"List {list_id}")
        if name in list_ids:
            stem = name
            suffix = 2
            name = f"{stem} ({suffix})"
            while name in list_ids or name in literal_names:
                suffix += 1
                name = f"{stem} ({suffix})"
        ordered_columns.append((name, list_id))
        list_ids[name] = list_id
        status_by_list_id[list_id] = name
        column_ids[name] = str(list_id)
    return ordered_columns, list_ids, status_by_list_id, column_ids


class LocalKanbanBoardAdapter:
    """Unified ``KanbanBoardSource`` adapter backed by ``LocalKanbanService``."""

    def __init__(
        self,
        service: Any | None = None,
        *,
        db_path: Path | str | None = None,
        service_getter: Callable[[], Any] | None = None,
    ) -> None:
        self._service: Any | None = service
        self._db_path: Path | str | None = db_path
        self._service_getter: Callable[[], Any] | None = service_getter

    # -- lazy DB & service resolution -----------------------------------------

    def local_db_exists(self) -> bool:
        """Return whether the local Kanban database exists without opening SQLite.

        Never invokes ``service_getter()`` or ``LocalKanbanService.connect()``
        so fresh profiles avoid eager database creation (TASK-21105).
        """
        if self._service is not None:
            if getattr(self._service, "is_memory_db", False):
                return True
            service_path = getattr(self._service, "db_path", None)
            if service_path is None:
                return True
            if str(service_path) == ":memory:":
                return True
            return Path(service_path).exists()
        if self._db_path is not None:
            if str(self._db_path) == ":memory:":
                return True
            return Path(self._db_path).exists()
        return False

    def _get_service(self) -> Any:
        """Return the underlying ``LocalKanbanService``, constructing lazily if needed."""
        if self._service is not None:
            return self._service
        if self._service_getter is not None:
            resolved = self._service_getter()
            if resolved is None:
                raise RuntimeError("LocalKanbanService is not available")
            self._service = resolved
            return self._service
        if self._db_path is not None:
            from .local_kanban_service import LocalKanbanService

            self._service = LocalKanbanService(db_path=self._db_path)
            return self._service
        raise RuntimeError(
            "LocalKanbanBoardAdapter requires a service, service_getter, or db_path"
        )

    @staticmethod
    def _board_dict_to_ref(
        board: dict[str, Any], *, read_only: bool = False
    ) -> BoardRef:
        board_id = int(board["id"])
        return BoardRef(
            board_key=f"{_LOCAL_BOARD_KEY_PREFIX}{board_id}",
            source_kind="local",
            name=str(board.get("name") or f"Board {board_id}"),
            read_only=read_only,
            origin="local_db",
            project_root=None,
        )

    @staticmethod
    def _capabilities_for(board_ref: BoardRef) -> BoardCapabilities:
        if not board_ref.read_only:
            return BoardCapabilities.local_default()
        return BoardCapabilities(
            can_manage_columns=False,
            can_edit_due_date=False,
            can_edit_assignees=False,
            can_edit_milestone=False,
            can_reorder_cards=False,
            can_delete_cards=False,
            can_add_checklist_items=False,
            read_only=True,
        )

    # -- board management -----------------------------------------------------

    async def first_board(
        self, *, allow_lazy_skip: bool = False
    ) -> BoardRef | None:
        """Return the first active local board without counting every board's children.

        Uses ``LocalKanbanService.first_active_board()`` (TASK-44714) when
        available so opening F9 on a profile with many boards stays O(1).
        """
        if allow_lazy_skip and not self.local_db_exists():
            return None
        service = self._get_service()
        first_fn = getattr(service, "first_active_board", None)
        if callable(first_fn):
            board = await first_fn()
            return self._board_dict_to_ref(board) if board is not None else None
        payload = await service.list_boards(
            include_archived=False,
            include_deleted=False,
            limit=1,
            offset=0,
        )
        boards = payload.get("boards") or []
        return self._board_dict_to_ref(boards[0]) if boards else None

    async def resolve_board(
        self, board_key: str, *, allow_lazy_skip: bool = False
    ) -> BoardRef | None:
        """Resolve one ``local:<id>`` board directly without scanning all boards."""
        cleaned = str(board_key or "").strip()
        if not cleaned.startswith(_LOCAL_BOARD_KEY_PREFIX):
            return None
        try:
            board_id = int(cleaned[len(_LOCAL_BOARD_KEY_PREFIX) :])
        except ValueError:
            return None
        if allow_lazy_skip and not self.local_db_exists():
            return None
        service = self._get_service()
        connection_fn = getattr(service, "connection", None)
        if callable(connection_fn):
            self._enforce_service_operation(service, "get_board")
            with connection_fn() as conn:
                try:
                    row = conn.execute(
                        "SELECT id, name FROM kanban_boards "
                        "WHERE id = ? AND is_archived = 0 AND is_deleted = 0",
                        (board_id,),
                    ).fetchone()
                finally:
                    conn.close()
            if row is None:
                return None
            return self._board_dict_to_ref(dict(row))
        get_board = getattr(service, "get_board", None)
        if callable(get_board):
            try:
                board = await get_board(board_id)
            except Exception:  # noqa: BLE001 - missing/deleted board resolves to None
                return None
            if not board or board.get("archived") or board.get("deleted"):
                return None
            return self._board_dict_to_ref(board)
        for board_ref in await self.list_boards(allow_lazy_skip=allow_lazy_skip):
            if board_ref.board_key == cleaned:
                return board_ref
        return None

    async def list_boards(self, *, allow_lazy_skip: bool = False) -> list[BoardRef]:
        """List active local boards.

        When ``allow_lazy_skip=True`` and ``local_db_exists()`` is ``False``,
        returns ``[]`` without invoking ``service_getter()`` or opening SQLite.
        """
        if allow_lazy_skip and not self.local_db_exists():
            return []
        service = self._get_service()
        boards: list[dict[str, Any]] = []
        offset = 0
        limit = 100
        while True:
            payload = await service.list_boards(
                include_archived=False,
                include_deleted=False,
                limit=limit,
                offset=offset,
            )
            batch = payload.get("boards") or []
            boards.extend(batch)
            pagination = payload.get("pagination") or {}
            if not batch or not pagination.get("has_more"):
                break
            next_offset = pagination.get("next_offset")
            offset = int(next_offset) if next_offset is not None else offset + len(batch)
        return [self._board_dict_to_ref(board) for board in boards]

    async def create_board(
        self,
        name: str,
        *,
        columns: Sequence[str] = DEFAULT_LOCAL_COLUMNS,
    ) -> BoardRef:
        """Create a new local board along with initial columns."""
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Board name must not be empty")
        service = self._get_service()
        board = await service.create_board(
            {"name": clean_name, "client_id": str(uuid4())}
        )
        board_id = int(board["id"])
        for position, column_name in enumerate(columns):
            clean_col = str(column_name).strip()
            if clean_col:
                await service.create_list(
                    board_id,
                    {
                        "name": clean_col,
                        "position": position,
                        "client_id": str(uuid4()),
                    },
                )
        return self._board_dict_to_ref(board)

    async def bootstrap_default_board(self) -> BoardRef:
        """Return the first active local board, or create the default ``Personal`` board."""
        existing = await self.first_board(allow_lazy_skip=False)
        if existing is not None:
            return existing
        return await self.create_board(
            DEFAULT_LOCAL_BOARD_NAME,
            columns=DEFAULT_LOCAL_COLUMNS,
        )

    async def rename_board(self, board_ref: BoardRef, new_name: str) -> BoardRef:
        """Rename an existing local board."""
        _require_writable(board_ref)
        board_id = _parse_board_id(board_ref)
        clean_name = new_name.strip()
        if not clean_name:
            raise ValueError("Board name must not be empty")
        updated = await self._get_service().update_board(
            board_id, {"name": clean_name}
        )
        return self._board_dict_to_ref(updated, read_only=board_ref.read_only)

    async def archive_board(self, board_ref: BoardRef) -> None:
        """Archive an existing local board."""
        _require_writable(board_ref)
        board_id = _parse_board_id(board_ref)
        await self._get_service().archive_board(board_id)

    # -- column management ----------------------------------------------------

    async def create_column(self, board_ref: BoardRef, name: str) -> int:
        """Create a new column (list) on ``board_ref`` and return its list id."""
        _require_writable(board_ref)
        board_id = _parse_board_id(board_ref)
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Column name must not be empty")
        created = await self._get_service().create_list(
            board_id,
            {"name": clean_name, "client_id": str(uuid4())},
        )
        return int(created["id"])

    async def rename_column(
        self, board_ref: BoardRef, list_id: int, new_name: str
    ) -> None:
        """Rename a column belonging to ``board_ref``."""
        _require_writable(board_ref)
        board_id = _parse_board_id(board_ref)
        clean_name = new_name.strip()
        if not clean_name:
            raise ValueError("Column name must not be empty")
        service = self._get_service()
        existing = await service.get_list(int(list_id))
        if int(existing["board_id"]) != board_id:
            raise ValueError(
                f"List {list_id} does not belong to board {board_id}"
            )
        await service.update_list(int(list_id), {"name": clean_name})

    async def reorder_columns(
        self, board_ref: BoardRef, ordered_list_ids: Sequence[int]
    ) -> None:
        """Persist a new column order on ``board_ref``."""
        _require_writable(board_ref)
        board_id = _parse_board_id(board_ref)
        ids = [int(list_id) for list_id in ordered_list_ids]
        if not ids:
            return
        await self._get_service().reorder_lists(board_id, {"ids": ids})

    async def archive_column(self, board_ref: BoardRef, list_id: int) -> None:
        """Archive a column belonging to ``board_ref``."""
        _require_writable(board_ref)
        board_id = _parse_board_id(board_ref)
        service = self._get_service()
        existing = await service.get_list(int(list_id))
        if int(existing["board_id"]) != board_id:
            raise ValueError(
                f"List {list_id} does not belong to board {board_id}"
            )
        await service.archive_list(int(list_id))

    # -- snapshot & card detail loading ---------------------------------------

    async def load_snapshot(self, board_ref: BoardRef) -> BoardSnapshot:
        """Load the full board snapshot with batched label and checklist-count queries."""
        board_id = _parse_board_id(board_ref)
        service = self._get_service()
        board = await service.get_board(board_id)
        board_name = str(board.get("name") or board_ref.name or f"Board {board_id}")
        lists_payload = await service.list_lists(
            board_id, include_archived=False, include_deleted=False
        )
        ordered_columns, list_ids, _status_by_list_id, column_ids = (
            _disambiguate_columns(lists_payload.get("lists") or [])
        )

        raw_cards_by_status: dict[str, list[dict[str, Any]]] = {}
        for status_name, list_id in ordered_columns:
            cards_payload = await service.list_cards(
                list_id, include_archived=False, include_deleted=False
            )
            raw_cards_by_status[status_name] = list(cards_payload.get("cards") or [])

        available_labels, labels_by_card, checklist_counts = (
            self._batch_load_board_metadata(service, board_id)
        )

        columns: dict[str, tuple[CardView, ...]] = {}
        for status_name, list_id in ordered_columns:
            cards: list[CardView] = []
            for card in raw_cards_by_status.get(status_name, ()):
                card_int_id = int(card["id"])
                total, done = checklist_counts.get(card_int_id, (0, 0))
                cards.append(
                    CardView(
                        id=str(card_int_id),
                        list_id=int(card.get("list_id") or list_id),
                        title=str(card.get("title") or ""),
                        status=status_name,
                        description=str(card.get("description") or ""),
                        priority=card.get("priority"),
                        due_date=card.get("due_date"),
                        labels=tuple(labels_by_card.get(card_int_id, ())),
                        assignees=(),
                        milestone=None,
                        checklists=(),
                        checklist_done=done,
                        checklist_total=total,
                        position=float(card.get("position") or 0),
                        updated_at=card.get("updated_at"),
                        source_path=None,
                        details_loaded=(total == 0),
                    )
                )
            columns[status_name] = tuple(cards)

        resolved_ref = BoardRef(
            board_key=f"{_LOCAL_BOARD_KEY_PREFIX}{board_id}",
            source_kind="local",
            name=board_name,
            read_only=board_ref.read_only,
            origin=board_ref.origin,
            project_root=None,
        )
        return BoardSnapshot(
            board_id=board_id,
            board_name=board_name,
            statuses=tuple(status for status, _ in ordered_columns),
            columns=columns,
            list_ids=list_ids,
            board_ref=resolved_ref,
            column_ids=column_ids,
            available_labels=available_labels,
            available_priorities=LOCAL_PRIORITIES,
            capabilities=self._capabilities_for(resolved_ref),
            parse_warnings=(),
        )

    @staticmethod
    def _batch_load_board_metadata(
        service: Any, board_id: int
    ) -> tuple[tuple[str, ...], dict[int, list[str]], dict[int, tuple[int, int]]]:
        """Fetch board labels, card-label assignments, and checklist counts in ONE connection."""
        available_labels: list[str] = []
        labels_by_card: dict[int, list[str]] = {}
        checklist_counts: dict[int, tuple[int, int]] = {}
        with service.connection() as conn:
            try:
                for row in conn.execute(
                    """
                    SELECT name
                    FROM kanban_labels
                    WHERE board_id = ?
                    ORDER BY name COLLATE NOCASE ASC, id ASC
                    """,
                    (board_id,),
                ).fetchall():
                    available_labels.append(str(row["name"]))

                for row in conn.execute(
                    """
                    SELECT cl.card_id, l.name
                    FROM kanban_card_labels cl
                    JOIN kanban_labels l ON l.id = cl.label_id
                    WHERE l.board_id = ?
                    ORDER BY l.id ASC
                    """,
                    (board_id,),
                ).fetchall():
                    labels_by_card.setdefault(int(row["card_id"]), []).append(
                        str(row["name"])
                    )

                for row in conn.execute(
                    """
                    SELECT cl.card_id,
                           COUNT(ci.id) AS total,
                           COALESCE(SUM(CASE WHEN ci.checked != 0 THEN 1 ELSE 0 END), 0) AS done
                    FROM kanban_checklists cl
                    JOIN kanban_cards c ON c.id = cl.card_id
                    LEFT JOIN kanban_checklist_items ci ON ci.checklist_id = cl.id
                    WHERE c.board_id = ?
                      AND c.is_deleted = 0
                      AND c.is_archived = 0
                    GROUP BY cl.card_id
                    """,
                    (board_id,),
                ).fetchall():
                    checklist_counts[int(row["card_id"])] = (
                        int(row["total"] or 0),
                        int(row["done"] or 0),
                    )
            finally:
                conn.close()
        return tuple(available_labels), labels_by_card, checklist_counts

    async def load_card_detail(
        self, board_ref: BoardRef, card_id: str
    ) -> CardView | None:
        """Load full card details (labels and all checklist items) in one read connection."""
        board_id = _parse_board_id(board_ref)
        try:
            card_int_id = _parse_int_id(card_id, "card")
        except ValueError:
            return None
        service = self._get_service()
        self._enforce_service_operation(service, "get_card")

        with service.connection() as conn:
            try:
                card_row = conn.execute(
                    "SELECT * FROM kanban_cards WHERE id = ?",
                    (card_int_id,),
                ).fetchone()
                if card_row is None:
                    return None
                if int(card_row["board_id"]) != board_id or bool(
                    int(card_row["is_deleted"] or 0)
                ):
                    return None

                list_rows = conn.execute(
                    """
                    SELECT id, name, position
                    FROM kanban_lists
                    WHERE board_id = ? AND is_archived = 0 AND is_deleted = 0
                    ORDER BY position ASC, id ASC
                    """,
                    (board_id,),
                ).fetchall()
                _, _, status_by_list_id, _ = _disambiguate_columns(
                    [dict(row) for row in list_rows]
                )
                list_id = int(card_row["list_id"])
                status_name = status_by_list_id.get(list_id)
                if status_name is None:
                    fallback_list = conn.execute(
                        "SELECT name FROM kanban_lists WHERE id = ?",
                        (list_id,),
                    ).fetchone()
                    status_name = (
                        str(fallback_list["name"])
                        if fallback_list is not None and fallback_list["name"]
                        else f"List {list_id}"
                    )

                label_rows = conn.execute(
                    """
                    SELECT labels.name
                    FROM kanban_labels labels
                    JOIN kanban_card_labels card_labels
                      ON card_labels.label_id = labels.id
                    WHERE card_labels.card_id = ?
                    ORDER BY labels.id ASC
                    """,
                    (card_int_id,),
                ).fetchall()
                labels = tuple(str(row["name"]) for row in label_rows)

                checklist_rows = conn.execute(
                    """
                    SELECT cl.id AS checklist_id,
                           cl.name AS checklist_name,
                           ci.id AS item_id,
                           ci.name AS item_name,
                           ci.checked AS checked
                    FROM kanban_checklists cl
                    JOIN kanban_checklist_items ci
                      ON ci.checklist_id = cl.id
                    WHERE cl.card_id = ?
                    ORDER BY cl.position ASC, cl.id ASC, ci.position ASC, ci.id ASC
                    """,
                    (card_int_id,),
                ).fetchall()
                checklist_items = tuple(
                    ChecklistItemView(
                        checklist_id=str(row["checklist_id"]),
                        checklist_name=str(
                            row["checklist_name"] or _DEFAULT_CHECKLIST_NAME
                        ),
                        item_id=str(row["item_id"]),
                        text=str(row["item_name"] or ""),
                        checked=bool(int(row["checked"] or 0)),
                    )
                    for row in checklist_rows
                )
            finally:
                conn.close()

        checklist_total = len(checklist_items)
        checklist_done = sum(1 for item in checklist_items if item.checked)

        return CardView(
            id=str(card_int_id),
            list_id=list_id,
            title=str(card_row["title"] or ""),
            status=status_name,
            description=str(card_row["description"] or ""),
            priority=card_row["priority"],
            due_date=card_row["due_date"],
            labels=labels,
            assignees=(),
            milestone=None,
            checklists=checklist_items,
            checklist_done=checklist_done,
            checklist_total=checklist_total,
            position=float(card_row["position"] or 0),
            updated_at=card_row["updated_at"],
            source_path=None,
            details_loaded=True,
        )

    # -- card mutations -------------------------------------------------------

    async def create_card(
        self, board_ref: BoardRef, payload: CardCreatePayload
    ) -> CardView:
        """Create a card on ``board_ref``, auto-creating any missing board labels."""
        _require_writable(board_ref)
        board_id = _parse_board_id(board_ref)
        title = payload.title.strip()
        if not title:
            raise ValueError("Card title must not be empty")
        list_id = await self._resolve_status_to_list_id(board_id, payload.status)

        request_data: dict[str, Any] = {
            "title": title,
            "client_id": str(uuid4()),
        }
        if payload.description:
            request_data["description"] = payload.description
        if payload.priority is not None:
            priority = payload.priority.strip().lower()
            if priority:
                request_data["priority"] = priority
        if payload.due_date is not None:
            due_date = payload.due_date.strip()
            if due_date:
                request_data["due_date"] = due_date

        service = self._get_service()
        created = await service.create_card(list_id, request_data)
        card_int_id = int(created["id"])
        if payload.labels:
            await self._sync_card_labels(board_id, card_int_id, payload.labels)
        return await self._load_card_detail_required(board_ref, str(card_int_id))

    async def update_card(
        self, board_ref: BoardRef, card_id: str, payload: CardUpdatePayload
    ) -> CardView:
        """Update card fields, sync labels, optionally move columns, and clear nullable fields."""
        _require_writable(board_ref)
        board_id = _parse_board_id(board_ref)
        card_int_id = _parse_int_id(card_id, "card")
        service = self._get_service()
        card = await self._require_card_in_board(service, board_id, card_int_id)

        update_data: dict[str, Any] = {}
        if payload.title is not None:
            clean_title = payload.title.strip()
            if not clean_title:
                raise ValueError("Card title must not be empty")
            update_data["title"] = clean_title
        if payload.description is not None:
            update_data["description"] = payload.description

        should_clear_priority = bool(payload.clear_priority)
        if not should_clear_priority and payload.priority is not None:
            priority = payload.priority.strip().lower()
            if priority:
                update_data["priority"] = priority
            else:
                should_clear_priority = True

        should_clear_due_date = bool(payload.clear_due_date)
        if not should_clear_due_date and payload.due_date is not None:
            due_date = payload.due_date.strip()
            if due_date:
                update_data["due_date"] = due_date
            else:
                should_clear_due_date = True

        if update_data:
            await service.update_card(card_int_id, update_data)

        if should_clear_priority or should_clear_due_date:
            # LocalKanbanService.update_card uses COALESCE(?, field), which cannot
            # set nullable columns back to NULL. Perform a targeted NULL update
            # inside service.transaction() while respecting policy enforcement.
            if not update_data:
                self._enforce_service_operation(service, "update_card")
            set_clauses: list[str] = []
            if should_clear_priority:
                set_clauses.append("priority = NULL")
            if should_clear_due_date:
                set_clauses.append("due_date = NULL")
            now = datetime.now(timezone.utc).isoformat()
            set_clauses.extend(["updated_at = ?", "version = version + 1"])
            with service.transaction() as conn:
                conn.execute(
                    f"UPDATE kanban_cards SET {', '.join(set_clauses)} WHERE id = ?",
                    (now, card_int_id),
                )
                record_activity = getattr(service, "_record_activity", None)
                if callable(record_activity) and not update_data:
                    record_activity(
                        conn,
                        board_id=board_id,
                        list_id=int(card["list_id"]),
                        card_id=card_int_id,
                        action_type="update",
                        entity_type="card",
                        entity_id=card_int_id,
                    )

        if payload.status is not None:
            target_list_id = await self._resolve_status_to_list_id(
                board_id, payload.status
            )
            if target_list_id != int(card["list_id"]):
                await service.move_card(
                    card_int_id, {"target_list_id": target_list_id}
                )

        if payload.labels is not None:
            await self._sync_card_labels(board_id, card_int_id, payload.labels)

        return await self._load_card_detail_required(board_ref, str(card_int_id))

    async def move_card(
        self,
        board_ref: BoardRef,
        card_id: str,
        target_status: str,
        *,
        position: int | None = None,
    ) -> CardView:
        """Move ``card_id`` to ``target_status`` (optionally at ``position``)."""
        _require_writable(board_ref)
        board_id = _parse_board_id(board_ref)
        card_int_id = _parse_int_id(card_id, "card")
        service = self._get_service()
        await self._require_card_in_board(service, board_id, card_int_id)
        target_list_id = await self._resolve_status_to_list_id(
            board_id, target_status
        )
        request_data: dict[str, Any] = {"target_list_id": target_list_id}
        if position is not None:
            request_data["position"] = int(position)
        await service.move_card(card_int_id, request_data)
        return await self._load_card_detail_required(board_ref, str(card_int_id))

    async def reorder_cards(
        self,
        board_ref: BoardRef,
        status: str,
        ordered_card_ids: Sequence[str],
    ) -> None:
        """Persist card ordering within column ``status``."""
        _require_writable(board_ref)
        board_id = _parse_board_id(board_ref)
        ids = [_parse_int_id(cid, "card") for cid in ordered_card_ids]
        if not ids:
            return
        list_id = await self._resolve_status_to_list_id(board_id, status)
        await self._get_service().reorder_cards(list_id, {"ids": ids})

    async def archive_card(self, board_ref: BoardRef, card_id: str) -> None:
        """Archive ``card_id`` out of the active board."""
        _require_writable(board_ref)
        board_id = _parse_board_id(board_ref)
        card_int_id = _parse_int_id(card_id, "card")
        service = self._get_service()
        await self._require_card_in_board(service, board_id, card_int_id)
        await service.archive_card(card_int_id)

    async def delete_card(self, board_ref: BoardRef, card_id: str) -> None:
        """Soft-delete ``card_id`` on ``board_ref``."""
        _require_writable(board_ref)
        board_id = _parse_board_id(board_ref)
        card_int_id = _parse_int_id(card_id, "card")
        service = self._get_service()
        await self._require_card_in_board(service, board_id, card_int_id)
        await service.delete_card(card_int_id)

    # -- checklist mutations --------------------------------------------------

    async def toggle_checklist_item(
        self,
        board_ref: BoardRef,
        card_id: str,
        checklist_id: str,
        item_id: str,
        checked: bool,
    ) -> CardView:
        """Toggle a checklist item's checked state and return the updated card view."""
        _require_writable(board_ref)
        board_id = _parse_board_id(board_ref)
        card_int_id = _parse_int_id(card_id, "card")
        checklist_int_id = _parse_int_id(checklist_id, "checklist")
        item_int_id = _parse_int_id(item_id, "checklist_item")
        service = self._get_service()
        await self._require_card_in_board(service, board_id, card_int_id)

        checklist = await service.get_checklist(checklist_int_id)
        if int(checklist["card_id"]) != card_int_id:
            raise ValueError(
                f"Checklist {checklist_int_id} does not belong to card {card_int_id}"
            )
        item = await service.get_checklist_item(item_int_id)
        if int(item["checklist_id"]) != checklist_int_id:
            raise ValueError(
                f"Checklist item {item_int_id} does not belong to checklist {checklist_int_id}"
            )

        await service.update_checklist_item(item_int_id, {"checked": bool(checked)})
        return await self._load_card_detail_required(board_ref, str(card_int_id))

    async def add_checklist_item(
        self,
        board_ref: BoardRef,
        card_id: str,
        text: str,
        *,
        checklist_id: str | None = None,
    ) -> CardView:
        """Append a checklist item, creating a default ``Checklist`` if none exists yet."""
        _require_writable(board_ref)
        board_id = _parse_board_id(board_ref)
        card_int_id = _parse_int_id(card_id, "card")
        clean_text = text.strip()
        if not clean_text:
            raise ValueError("Checklist item text must not be empty")
        service = self._get_service()
        await self._require_card_in_board(service, board_id, card_int_id)

        if checklist_id is not None:
            target_checklist_id = _parse_int_id(checklist_id, "checklist")
            checklist = await service.get_checklist(target_checklist_id)
            if int(checklist["card_id"]) != card_int_id:
                raise ValueError(
                    f"Checklist {target_checklist_id} does not belong to card {card_int_id}"
                )
        else:
            existing_checklists = (
                await service.list_checklists(card_int_id)
            ).get("checklists") or []
            if existing_checklists:
                target_checklist_id = int(existing_checklists[0]["id"])
            else:
                created = await service.create_checklist(
                    card_int_id, {"name": _DEFAULT_CHECKLIST_NAME}
                )
                target_checklist_id = int(created["id"])

        await service.create_checklist_item(
            target_checklist_id, {"name": clean_text, "checked": False}
        )
        return await self._load_card_detail_required(board_ref, str(card_int_id))

    # -- internal helpers -----------------------------------------------------

    async def _resolve_status_to_list_id(self, board_id: int, status: str) -> int:
        service = self._get_service()
        lists_payload = await service.list_lists(
            board_id, include_archived=False, include_deleted=False
        )
        _, list_ids, _, _ = _disambiguate_columns(lists_payload.get("lists") or [])
        if status in list_ids:
            return list_ids[status]
        target_cf = status.strip().casefold()
        for name, list_id in list_ids.items():
            if name.strip().casefold() == target_cf:
                return list_id
        raise ValueError(f"Unknown column {status!r} on local board {board_id}")

    async def _sync_card_labels(
        self, board_id: int, card_int_id: int, desired_labels: Sequence[str]
    ) -> None:
        normalized: list[str] = []
        seen_cf: set[str] = set()
        for raw in desired_labels:
            cleaned = str(raw).strip()
            if not cleaned:
                continue
            key = cleaned.casefold()
            if key not in seen_cf:
                seen_cf.add(key)
                normalized.append(cleaned)

        service = self._get_service()
        board_labels = (await service.list_labels(board_id)).get("labels") or []
        by_exact = {str(lbl["name"]): int(lbl["id"]) for lbl in board_labels}
        by_cf = {str(lbl["name"]).casefold(): int(lbl["id"]) for lbl in board_labels}

        desired_ids: list[int] = []
        for label_name in normalized:
            label_id = by_exact.get(label_name)
            if label_id is None:
                label_id = by_cf.get(label_name.casefold())
            if label_id is None:
                created = await service.create_label(
                    board_id,
                    {"name": label_name, "color": DEFAULT_LABEL_COLOR},
                )
                label_id = int(created["id"])
                by_exact[label_name] = label_id
                by_cf[label_name.casefold()] = label_id
            desired_ids.append(label_id)

        current_labels = (
            await service.list_card_labels(card_int_id)
        ).get("labels") or []
        current_ids = {int(lbl["id"]) for lbl in current_labels}
        desired_id_set = set(desired_ids)

        for label_id in desired_ids:
            if label_id not in current_ids:
                await service.assign_label_to_card(card_int_id, label_id)
        for label_id in current_ids:
            if label_id not in desired_id_set:
                await service.remove_label_from_card(card_int_id, label_id)

    @staticmethod
    async def _require_card_in_board(
        service: Any, board_id: int, card_int_id: int
    ) -> dict[str, Any]:
        card = await service.get_card(card_int_id)
        if int(card["board_id"]) != board_id:
            raise ValueError(
                f"Card {card_int_id} does not belong to board {board_id}"
            )
        return card

    async def _load_card_detail_required(
        self, board_ref: BoardRef, card_id: str
    ) -> CardView:
        card = await self.load_card_detail(board_ref, card_id)
        if card is None:
            raise ValueError(
                f"Card {card_id!r} not found on board {board_ref.board_key!r}"
            )
        return card

    @staticmethod
    def _enforce_service_operation(service: Any, operation_name: str) -> None:
        enforce = getattr(service, "_enforce", None)
        action_id_fn = getattr(service, "_local_action_id", None)
        if callable(enforce) and callable(action_id_fn):
            enforce(action_id_fn(operation_name))


__all__ = [
    "DEFAULT_LABEL_COLOR",
    "DEFAULT_LOCAL_BOARD_NAME",
    "DEFAULT_LOCAL_COLUMNS",
    "LOCAL_PRIORITIES",
    "LocalKanbanBoardAdapter",
]
