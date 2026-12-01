"""Synchronous agent-tool adapter over ``LocalKanbanService`` (TASK-43781).

Keeps ``LocalKanbanService`` and ``tldw_api`` off the boot path (ADR-097) and
preserves lazy ``tldw_chatbook_kanban.db`` creation (ADR-237): the service
factory runs only when a Kanban tool is actually called.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Coroutine, Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, TypeVar

if TYPE_CHECKING:
    from tldw_chatbook.Kanban_Interop.local_kanban_service import LocalKanbanService

_T = TypeVar("_T")


def _run_sync(coro: Coroutine[Any, Any, _T]) -> _T:
    """Run one ``LocalKanbanService`` coroutine from synchronous tool code.

    Tool handlers run on worker threads with no loop, so ``asyncio.run`` is
    the normal path. That is safe across threads because the store opens a
    fresh connection per operation (``LocalKanbanService.connect``). A caller
    that already sits on a running loop (a test, or UI code) gets a one-off
    thread, since a loop cannot nest a second loop inside itself.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _require_positive_int(args: Mapping[str, Any], key: str) -> int:
    value = args.get(key)
    # bool is an int subclass; True would otherwise pass as card_id 1.
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"'{key}' must be a positive integer")
    return value


def _optional_positive_int(args: Mapping[str, Any], key: str) -> int | None:
    return None if args.get(key) is None else _require_positive_int(args, key)


class KanbanToolService:
    """Lazy sync facade over ``LocalKanbanService`` for agent tools.

    Every handler returns JSON text, the contract ``LocalToolSpec`` documents
    (args dict -> text); the store's dict rows are serialized here once.
    """

    def __init__(
        self,
        service_factory: Callable[[], LocalKanbanService],
        *,
        read_only: bool = False,
    ) -> None:
        self._service_factory = service_factory
        #: A temporary chat must not change the durable store. The mutating
        #: tools are not offered to it, and these handlers refuse as well.
        self.read_only = read_only

    def _service(self) -> LocalKanbanService:
        service = self._service_factory()
        if service is None:
            raise RuntimeError("Local Kanban service is unavailable")
        return service

    def _require_writable(self) -> None:
        if self.read_only:
            raise RuntimeError(
                "Kanban is read-only in a temporary chat; save the chat first"
            )

    @staticmethod
    def _text(payload: Any) -> str:
        return json.dumps(payload, ensure_ascii=False, default=str)

    def list_boards(self, args: Mapping[str, Any]) -> str:
        include_archived = bool(args.get("include_archived", False))
        return self._text(
            _run_sync(self._service().list_boards(include_archived=include_archived))
        )

    def list_cards(self, args: Mapping[str, Any]) -> str:
        board_id = _require_positive_int(args, "board_id")
        list_id = _optional_positive_int(args, "list_id")
        include_archived = bool(args.get("include_archived", False))
        return self._text(_run_sync(self._load_cards(board_id, list_id, include_archived)))

    async def _load_cards(
        self, board_id: int, list_id: int | None, include_archived: bool
    ) -> dict[str, Any]:
        """One board's lists plus its cards, so ``target_list_id`` is discoverable."""
        service = self._service()
        lists_resp = await service.list_lists(board_id, include_archived=include_archived)
        lists = [
            {"id": row.get("id"), "name": row.get("name"), "position": row.get("position")}
            for row in (lists_resp.get("lists", []) if isinstance(lists_resp, dict) else [])
            if isinstance(row, dict)
        ]
        wanted = [list_id] if list_id is not None else [row["id"] for row in lists]
        cards: list[dict[str, Any]] = []
        for wanted_id in wanted:
            cards_resp = await service.list_cards(wanted_id, include_archived=include_archived)
            cards.extend(
                row
                for row in (cards_resp.get("cards", []) if isinstance(cards_resp, dict) else [])
                if isinstance(row, dict)
            )
        return {"board_id": board_id, "lists": lists, "cards": cards, "total": len(cards)}

    def get_card(self, args: Mapping[str, Any]) -> str:
        card_id = _require_positive_int(args, "card_id")
        return self._text(_run_sync(self._service().get_card(card_id)))

    def move_card(self, args: Mapping[str, Any]) -> str:
        self._require_writable()
        card_id = _require_positive_int(args, "card_id")
        target_list_id = _require_positive_int(args, "target_list_id")
        payload: dict[str, Any] = {"target_list_id": target_list_id}
        if args.get("position") is not None:
            position = args["position"]
            if isinstance(position, bool) or not isinstance(position, int) or position < 0:
                raise ValueError("'position' must be a non-negative integer")
            payload["position"] = position
        return self._text(_run_sync(self._service().move_card(card_id, payload)))

    def update_card(self, args: Mapping[str, Any]) -> str:
        self._require_writable()
        card_id = _require_positive_int(args, "card_id")
        payload = {field: args[field] for field in ("title", "description", "priority", "metadata") if args.get(field) is not None}
        if not payload:
            raise ValueError(
                "At least one of 'title', 'description', 'priority', or 'metadata' is required"
            )
        expected_version = _optional_positive_int(args, "expected_version")
        return self._text(
            _run_sync(
                self._service().update_card(card_id, payload, expected_version=expected_version)
            )
        )

    def add_comment(self, args: Mapping[str, Any]) -> str:
        self._require_writable()
        card_id = _require_positive_int(args, "card_id")
        content = args.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("'content' must be a non-empty string")
        return self._text(
            _run_sync(self._service().create_comment(card_id, {"content": content.strip()}))
        )
