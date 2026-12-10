"""Mode-aware routing for the study quiz compat seam."""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from enum import Enum
from typing import Any, Optional

from ..tldw_api.exceptions import APIResponseError
from .quiz_normalizers import (
    normalize_quiz_attempt_record,
    normalize_quiz_question_record,
    normalize_quiz_record,
)


class QuizBackend(str, Enum):
    LOCAL = "local"
    SERVER = "server"


_LOCAL_UNSUPPORTED_CAPABILITIES = [
    {
        "operation_id": "quiz.workspace.local",
        "source": "local",
        "supported": False,
        "reason_code": "scope_not_supported",
        "user_message": "Workspace-scoped quizzes and attempts are unavailable in local mode; use global local quizzes or server workspace mode.",
        "affected_action_ids": [
            "quiz.attempt.create.local",
            "quiz.attempt.observe.local",
            "quiz.create.local",
            "quiz.list.local",
        ],
    }
]


class QuizScopeService:
    """Route quiz actions to local or server backends and normalize outputs."""

    _ALLOWED_SCOPE_TYPES = {"global", "workspace"}

    def __init__(
        self,
        *,
        local_service: Any = None,
        server_service: Any = None,
        policy_enforcer: Any = None,
    ):
        self.local_service = local_service
        self.server_service = server_service
        self.policy_enforcer = policy_enforcer

    def _resolve_backend(self, mode: QuizBackend | str | None) -> QuizBackend:
        if isinstance(mode, QuizBackend):
            return mode
        normalized_mode = str(mode or "local").strip().lower()
        try:
            return QuizBackend(normalized_mode)
        except ValueError as exc:
            raise ValueError(f"Invalid quiz backend: {mode}") from exc

    def _service_for(self, backend: QuizBackend) -> Any:
        if backend is QuizBackend.LOCAL:
            if self.local_service is None:
                raise ValueError("Local quiz backend is unavailable.")
            return self.local_service
        if self.server_service is None:
            raise ValueError("Server quiz backend is unavailable.")
        return self.server_service

    async def _maybe_await(self, result: Any) -> Any:
        if inspect.isawaitable(result):
            return await result
        return result

    @staticmethod
    def _items_from_list_response(records: Any) -> list[Any]:
        if records is None:
            return []
        if isinstance(records, Mapping):
            items = records.get("items")
            if items is None:
                return []
            return list(items)
        entries = getattr(records, "items", None)
        return list(entries) if isinstance(entries, list) else list(records)

    def _enforce_policy(self, action_id: str) -> None:
        if self.policy_enforcer is None:
            return
        self.policy_enforcer.require_allowed(action_id=action_id)

    def list_unsupported_capabilities(
        self,
        *,
        mode: QuizBackend | str | None = None,
    ) -> list[dict[str, Any]]:
        backend = self._resolve_backend(mode)
        if backend is QuizBackend.LOCAL:
            return [dict(item) for item in _LOCAL_UNSUPPORTED_CAPABILITIES]
        return []

    @staticmethod
    def _quiz_action_id(backend: QuizBackend, action: str) -> str:
        return f"quiz.{action}.{backend.value}"

    @staticmethod
    def _quiz_question_action_id(backend: QuizBackend, action: str) -> str:
        return f"quiz.question.{action}.{backend.value}"

    @staticmethod
    def _quiz_attempt_action_id(backend: QuizBackend, action: str) -> str:
        return f"quiz.attempt.{action}.{backend.value}"

    @staticmethod
    def _quiz_question_mutation_action_id(backend: QuizBackend) -> str:
        # The audited registry currently exposes question-level list/detail rows
        # but not question create/update/delete rows, so mutations proxy through
        # the question-detail surface rather than the broader quiz resource.
        return f"quiz.question.detail.{backend.value}"

    @classmethod
    def _normalize_scope(
        self, scope_type: Optional[str], workspace_id: Optional[str]
    ) -> tuple[str, Optional[str]]:
        normalized_scope = str(scope_type or "global").strip().lower()
        if normalized_scope not in self._ALLOWED_SCOPE_TYPES:
            raise ValueError(f"Invalid quiz scope_type: {scope_type}")
        normalized_workspace_id = str(workspace_id or "").strip() or None
        if normalized_scope == "workspace" and normalized_workspace_id is None:
            raise ValueError("workspace_id is required when scope_type='workspace'")
        return normalized_scope, normalized_workspace_id

    @staticmethod
    def _filter_quiz_scope(
        record: Mapping[str, Any], *, scope_type: str, workspace_id: Optional[str]
    ) -> bool:
        record_workspace_id = record.get("workspace_id")
        if scope_type == "global":
            return record_workspace_id is None
        return record_workspace_id == workspace_id

    async def _load_scoped_server_quizzes(
        self,
        *,
        service: Any,
        q: Optional[str],
        limit: int,
        offset: int,
        scope_type: str,
        workspace_id: Optional[str],
    ) -> list[dict[str, Any]]:
        if limit == 0:
            return []
        scoped_page = getattr(service, "list_scoped_quizzes", None)
        read_page = scoped_page or service.list_quizzes
        scope_args = (
            {"workspace_id": workspace_id if scope_type == "workspace" else None}
            if scoped_page
            else {}
        )
        # The quiz endpoint accepts up to 200 records. Scope-aware endpoints can
        # skip directly to the requested offset; if a server returns mixed rows,
        # rewind and apply the offset to matching records only.
        page_size = min(limit, 200) if limit > 0 else 200
        direct_offset = bool(scoped_page and offset >= 0)
        page_offset = offset if direct_offset else 0
        skip = 0 if direct_offset else max(offset, 0)
        records = []
        while True:
            response = await self._maybe_await(
                read_page(q=q, limit=page_size, offset=page_offset, **scope_args)
            )
            page_items = self._items_from_list_response(response)
            if direct_offset and offset and any(
                not self._filter_quiz_scope(
                    item, scope_type=scope_type, workspace_id=workspace_id
                )
                for item in page_items
            ):
                direct_offset = False
                page_offset, skip = 0, offset
                records.clear()
                continue
            for item in page_items:
                if not self._filter_quiz_scope(
                    item, scope_type=scope_type, workspace_id=workspace_id
                ):
                    continue
                if skip:
                    skip -= 1
                    continue
                records.append(normalize_quiz_record("server", item))
                if offset >= 0 and len(records) == limit:
                    return records
            if len(page_items) < page_size:
                break
            page_offset += len(page_items)
        if offset < 0:
            records = records[offset:]
            return records[:limit] if limit >= 0 else records
        return records

    async def list_quizzes(
        self,
        *,
        mode: QuizBackend | str | None = None,
        scope_type: Optional[str] = None,
        workspace_id: Optional[str] = None,
        q: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        backend = self._resolve_backend(mode)
        self._enforce_policy(self._quiz_action_id(backend, "list"))
        service = self._service_for(backend)
        normalized_q = str(q or "").strip() or None
        normalized_scope_type, normalized_workspace_id = self._normalize_scope(
            scope_type, workspace_id
        )

        if backend is QuizBackend.LOCAL:
            if normalized_scope_type == "workspace":
                raise ValueError("Workspace Study is unavailable in local mode")
            records = await self._maybe_await(
                service.list_quizzes(q=normalized_q, limit=limit, offset=offset)
            )
            items = self._items_from_list_response(records)
            return [normalize_quiz_record(backend.value, record) for record in items]

        scoped_list = getattr(service, "list_workspace_quizzes", None)
        if normalized_scope_type == "workspace" and callable(scoped_list):
            response = await scoped_list(
                normalized_workspace_id, q=normalized_q, limit=limit, offset=offset
            )
            return [
                row
                for record in self._items_from_list_response(response)
                if self._filter_quiz_scope(
                    row := normalize_quiz_record("server", record),
                    scope_type="workspace",
                    workspace_id=normalized_workspace_id,
                )
            ]

        return await self._load_scoped_server_quizzes(
            service=service,
            q=normalized_q,
            limit=limit,
            offset=offset,
            scope_type=normalized_scope_type,
            workspace_id=normalized_workspace_id,
        )

    async def get_local_quiz(self, quiz_id: str) -> dict[str, Any] | None:
        """Read one canonical Local quiz by ID, including beyond the list page."""
        self._enforce_policy(self._quiz_action_id(QuizBackend.LOCAL, "list"))
        service = self._service_for(QuizBackend.LOCAL)
        record = await self._maybe_await(service.get_quiz(quiz_id))
        return normalize_quiz_record("local", record) if record else None

    async def get_workspace_quiz(self, *, quiz_id: str, workspace_id: str) -> dict[str, Any] | None:
        """Get the exact native Server quiz if it still belongs to the workspace."""
        _, workspace_id = self._normalize_scope("workspace", workspace_id)
        self._enforce_policy(self._quiz_action_id(QuizBackend.SERVER, "list"))
        service = self._service_for(QuizBackend.SERVER)
        try:
            record = await service.get_quiz(quiz_id)
        except APIResponseError as exc:
            if exc.status_code == 404:
                return None
            raise
        if not record:
            return None
        result = normalize_quiz_record("server", record)
        if (
            result.get("workspace_id") != workspace_id
            or str(result.get("backing_id")) != str(quiz_id)
            or result.get("deleted")
        ):
            return None
        return result

    async def count_quizzes(
        self,
        *,
        mode: QuizBackend | str | None = None,
    ) -> int:
        """Count non-deleted quizzes in the given mode.

        Args:
            mode: The quiz backend to count in; only the local backend is
                supported (see Raises).

        Returns:
            The exact number of non-deleted local quizzes.

        Raises:
            ValueError: For server mode (no count-only backend seam exists;
                see the inline comment).
        """
        backend = self._resolve_backend(mode)
        self._enforce_policy(self._quiz_action_id(backend, "list"))
        if backend is QuizBackend.LOCAL:
            return int(
                await self._maybe_await(self._service_for(backend).count_quizzes())
            )
        # The server quiz backend does not expose a dedicated count-only
        # seam today (``list_quizzes``'s server branch pages through the
        # full quiz collection to build normalized records). Rather than
        # issuing a full paginated fetch just to read a number, mirror the
        # unsupported-count contract established by
        # ``NotesScopeService.count_notes``.
        raise ValueError(
            "Server quiz counts are not supported; use list_quizzes for a scoped total."
        )

    async def create_quiz(
        self,
        *,
        mode: QuizBackend | str | None = None,
        scope_type: Optional[str] = None,
        workspace_id: Optional[str] = None,
        name: str,
        description: Optional[str] = None,
        time_limit_seconds: Optional[int] = None,
        passing_score: Optional[int] = None,
    ) -> dict[str, Any]:
        backend = self._resolve_backend(mode)
        self._enforce_policy(self._quiz_action_id(backend, "create"))
        service = self._service_for(backend)
        normalized_scope_type, normalized_workspace_id = self._normalize_scope(
            scope_type, workspace_id
        )
        if backend is QuizBackend.LOCAL and normalized_scope_type == "workspace":
            raise ValueError("Workspace Study is unavailable in local mode")
        result = await self._maybe_await(
            service.create_quiz(
                name=name,
                description=description,
                time_limit_seconds=time_limit_seconds,
                passing_score=passing_score,
                workspace_id=normalized_workspace_id
                if normalized_scope_type == "workspace"
                else None,
            )
        )
        return normalize_quiz_record(backend.value, result)

    async def delete_quiz(
        self,
        *,
        mode: QuizBackend | str | None = None,
        quiz_id: str | int,
        expected_version: Optional[int] = None,
        hard_delete: bool = False,
    ) -> bool:
        backend = self._resolve_backend(mode)
        self._enforce_policy(self._quiz_action_id(backend, "delete"))
        service = self._service_for(backend)
        result = await self._maybe_await(
            service.delete_quiz(
                quiz_id,
                expected_version=expected_version,
                hard_delete=hard_delete,
            )
        )
        if isinstance(result, Mapping):
            return str(result.get("status") or "").strip().lower() == "deleted"
        return bool(result)

    async def list_questions(
        self,
        *,
        mode: QuizBackend | str | None = None,
        quiz_id: str | int,
        q: Optional[str] = None,
        include_answers: bool = False,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        backend = self._resolve_backend(mode)
        self._enforce_policy(self._quiz_question_action_id(backend, "list"))
        service = self._service_for(backend)
        normalized_q = str(q or "").strip() or None
        records = await self._maybe_await(
            service.list_questions(
                quiz_id,
                q=normalized_q,
                include_answers=include_answers,
                limit=limit,
                offset=offset,
            )
        )
        items = self._items_from_list_response(records)
        return [
            normalize_quiz_question_record(backend.value, record) for record in items
        ]

    async def create_question(
        self,
        *,
        mode: QuizBackend | str | None = None,
        quiz_id: str | int,
        **payload: Any,
    ) -> dict[str, Any]:
        backend = self._resolve_backend(mode)
        self._enforce_policy(self._quiz_question_mutation_action_id(backend))
        service = self._service_for(backend)
        result = await self._maybe_await(service.create_question(quiz_id, **payload))
        return normalize_quiz_question_record(backend.value, result)

    async def delete_question(
        self,
        *,
        mode: QuizBackend | str | None = None,
        question_id: str | int,
        quiz_id: Optional[str | int] = None,
        expected_version: Optional[int] = None,
        hard_delete: bool = False,
    ) -> bool:
        backend = self._resolve_backend(mode)
        self._enforce_policy(self._quiz_question_mutation_action_id(backend))
        service = self._service_for(backend)
        kwargs: dict[str, Any] = {
            "expected_version": expected_version,
            "hard_delete": hard_delete,
        }
        if quiz_id is not None:
            kwargs["quiz_id"] = quiz_id
        result = await self._maybe_await(service.delete_question(question_id, **kwargs))
        if isinstance(result, Mapping):
            return str(result.get("status") or "").strip().lower() == "deleted"
        return bool(result)

    async def start_attempt(
        self,
        *,
        mode: QuizBackend | str | None = None,
        scope_type: Optional[str] = None,
        workspace_id: Optional[str] = None,
        quiz_id: str | int,
    ) -> dict[str, Any]:
        backend = self._resolve_backend(mode)
        self._enforce_policy(self._quiz_attempt_action_id(backend, "create"))
        normalized_scope_type, _ = self._normalize_scope(scope_type, workspace_id)
        if backend is QuizBackend.LOCAL and normalized_scope_type == "workspace":
            raise ValueError("Workspace Study is unavailable in local mode")
        service = self._service_for(backend)
        result = await self._maybe_await(service.start_attempt(quiz_id))
        return normalize_quiz_attempt_record(backend.value, result)

    async def submit_attempt(
        self,
        *,
        mode: QuizBackend | str | None = None,
        scope_type: Optional[str] = None,
        workspace_id: Optional[str] = None,
        attempt_id: str | int,
        answers: list[dict[str, Any]],
    ) -> dict[str, Any]:
        backend = self._resolve_backend(mode)
        self._enforce_policy(self._quiz_attempt_action_id(backend, "observe"))
        normalized_scope_type, _ = self._normalize_scope(scope_type, workspace_id)
        if backend is QuizBackend.LOCAL and normalized_scope_type == "workspace":
            raise ValueError("Workspace Study is unavailable in local mode")
        service = self._service_for(backend)
        result = await self._maybe_await(
            service.submit_attempt(attempt_id, answers=answers)
        )
        return normalize_quiz_attempt_record(backend.value, result)

    async def list_attempts(
        self,
        *,
        mode: QuizBackend | str | None = None,
        scope_type: Optional[str] = None,
        workspace_id: Optional[str] = None,
        quiz_id: Optional[str | int] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        backend = self._resolve_backend(mode)
        self._enforce_policy(self._quiz_attempt_action_id(backend, "observe"))
        normalized_scope_type, _ = self._normalize_scope(scope_type, workspace_id)
        if backend is QuizBackend.LOCAL and normalized_scope_type == "workspace":
            raise ValueError("Workspace Study is unavailable in local mode")
        service = self._service_for(backend)
        records = await self._maybe_await(
            service.list_attempts(quiz_id=quiz_id, limit=limit, offset=offset)
        )
        items = self._items_from_list_response(records)
        return [
            normalize_quiz_attempt_record(backend.value, record) for record in items
        ]

    async def get_attempt(
        self,
        *,
        mode: QuizBackend | str | None = None,
        scope_type: Optional[str] = None,
        workspace_id: Optional[str] = None,
        attempt_id: str | int,
        include_questions: bool = False,
        include_answers: bool = False,
    ) -> dict[str, Any]:
        backend = self._resolve_backend(mode)
        self._enforce_policy(self._quiz_attempt_action_id(backend, "observe"))
        normalized_scope_type, _ = self._normalize_scope(scope_type, workspace_id)
        if backend is QuizBackend.LOCAL and normalized_scope_type == "workspace":
            raise ValueError("Workspace Study is unavailable in local mode")
        service = self._service_for(backend)
        result = await self._maybe_await(
            service.get_attempt(
                attempt_id,
                include_questions=include_questions,
                include_answers=include_answers,
            )
        )
        return normalize_quiz_attempt_record(backend.value, result)
