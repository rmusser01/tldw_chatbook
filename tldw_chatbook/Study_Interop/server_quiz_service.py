"""Thin server-backed quiz service around the shared quizzes API client."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Optional, Protocol

from ..runtime_policy.bootstrap import build_runtime_api_client_provider_from_config
from ..runtime_policy.types import PolicyDeniedError


def _quiz_payload(response: Any) -> Any:
    """Convert typed API records and envelopes, including their nested models."""
    if isinstance(response, list):
        return [_quiz_payload(item) for item in response]
    if hasattr(response, "model_dump"):
        return response.model_dump(mode="json")
    return response


class ServerQuizClient(Protocol):
    """Client methods ServerQuizService calls (TASK-36953.1)."""

    async def create_quiz(self, *args: Any, **kwargs: Any) -> Any: ...
    async def create_quiz_question(self, *args: Any, **kwargs: Any) -> Any: ...
    async def delete_quiz(self, *args: Any, **kwargs: Any) -> Any: ...
    async def delete_quiz_question(self, *args: Any, **kwargs: Any) -> Any: ...
    async def get_quiz(self, *args: Any, **kwargs: Any) -> Any: ...
    async def get_quiz_attempt(self, *args: Any, **kwargs: Any) -> Any: ...
    async def list_quiz_attempts(self, *args: Any, **kwargs: Any) -> Any: ...
    async def list_quiz_questions(self, *args: Any, **kwargs: Any) -> Any: ...
    async def list_quizzes(self, *args: Any, **kwargs: Any) -> Any: ...
    async def start_quiz_attempt(self, *args: Any, **kwargs: Any) -> Any: ...
    async def submit_quiz_attempt(self, *args: Any, **kwargs: Any) -> Any: ...


class ServerQuizService:
    def __init__(
        self,
        client: Optional[ServerQuizClient],
        *,
        client_provider: Any | None = None,
        policy_enforcer: Any | None = None,
    ):
        self.client = client
        self.client_provider = client_provider
        self.policy_enforcer = policy_enforcer

    @classmethod
    def from_config(
        cls,
        app_config: dict[str, Any],
        *,
        policy_enforcer: Any | None = None,
    ) -> "ServerQuizService":
        return cls(
            client=None,
            client_provider=build_runtime_api_client_provider_from_config(app_config),
            policy_enforcer=policy_enforcer,
        )

    @classmethod
    def from_server_context_provider(
        cls,
        provider: Any,
        *,
        policy_enforcer: Any | None = None,
    ) -> "ServerQuizService":
        return cls(
            client=None,
            client_provider=provider,
            policy_enforcer=policy_enforcer,
        )

    def _require_client(self) -> ServerQuizClient:
        if self.client is not None:
            return self.client
        if self.client_provider is not None:
            return self.client_provider.build_client()
        raise ValueError("TLDW API client is required for server quiz operations.")

    def _enforce(self, action_id: str) -> None:
        if self.policy_enforcer is None:
            return
        require_allowed = getattr(self.policy_enforcer, "require_allowed", None)
        require_ui_action_allowed = getattr(
            self.policy_enforcer, "require_ui_action_allowed", None
        )
        if callable(require_allowed):
            require_allowed(action_id=action_id)
            return
        if callable(require_ui_action_allowed):
            decision = require_ui_action_allowed(action_id=action_id)
            if decision is not None and getattr(decision, "allowed", True) is False:
                raise PolicyDeniedError(
                    action_id=action_id,
                    reason_code=getattr(decision, "reason_code", None)
                    or "authority_denied",
                    user_message=getattr(decision, "user_message", None)
                    or "Server quiz action is not allowed.",
                    effective_source=getattr(decision, "effective_source", None)
                    or "server",
                    authority_owner=getattr(decision, "authority_owner", None)
                    or "server",
                )

    @staticmethod
    def _quiz_action_id(action: str) -> str:
        return f"quiz.{action}.server"

    @staticmethod
    def _quiz_question_action_id(action: str) -> str:
        return f"quiz.question.{action}.server"

    @staticmethod
    def _quiz_attempt_action_id(action: str) -> str:
        return f"quiz.attempt.{action}.server"

    @staticmethod
    def _coerce_quiz_id(quiz_id: str | int | None) -> Optional[int]:
        if quiz_id in {None, ""}:
            return None
        return int(str(quiz_id))

    @staticmethod
    def _coerce_attempt_id(attempt_id: str | int) -> int:
        return int(str(attempt_id))

    async def list_quizzes(
        self, *, q: Optional[str] = None, limit: int = 100, offset: int = 0
    ) -> Any:
        return await self._quiz_page(q=q, limit=limit, offset=offset)

    async def list_scoped_quizzes(
        self, *, workspace_id: str | None, q: str | None, limit: int, offset: int
    ) -> Any:
        """Select one workspace or the global quiz collection before pagination."""
        return await self._quiz_page(
            q=q,
            limit=limit,
            offset=offset,
            workspace_id=workspace_id,
            include_workspace_items=False,
        )

    async def list_workspace_quizzes(
        self,
        workspace_id: str,
        *,
        q: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> Any:
        return await self.list_scoped_quizzes(
            workspace_id=workspace_id, q=q, limit=limit, offset=offset
        )

    async def _quiz_page(self, **params: Any) -> Any:
        self._enforce(self._quiz_action_id("list"))
        response = await self._require_client().list_quizzes(**params)
        return _quiz_payload(response)

    async def get_quiz(self, quiz_id: str | int) -> Any:
        self._enforce(self._quiz_action_id("detail"))
        response = await self._require_client().get_quiz(self._coerce_quiz_id(quiz_id))
        return _quiz_payload(response)

    async def create_quiz(
        self,
        *,
        name: str,
        description: Optional[str] = None,
        workspace_id: Optional[str] = None,
        time_limit_seconds: Optional[int] = None,
        passing_score: Optional[int] = None,
    ) -> Any:
        # Deferred import: avoid module-scope tldw_api schema import (task-285 phase 2).
        from ..tldw_api import QuizCreateRequest

        self._enforce(self._quiz_action_id("create"))
        response = await self._require_client().create_quiz(
            QuizCreateRequest(
                name=name,
                description=description,
                workspace_id=workspace_id,
                time_limit_seconds=time_limit_seconds,
                passing_score=passing_score,
            )
        )
        return _quiz_payload(response)

    async def delete_quiz(
        self,
        quiz_id: str | int,
        *,
        expected_version: Optional[int] = None,
        hard_delete: bool = False,
    ) -> bool:
        self._enforce(self._quiz_action_id("delete"))
        result = await self._require_client().delete_quiz(
            self._coerce_quiz_id(quiz_id),
            expected_version=expected_version,
            hard=hard_delete,
        )
        if isinstance(result, Mapping):
            return str(result.get("status") or "").strip().lower() == "deleted"
        return bool(result)

    async def list_questions(
        self,
        quiz_id: str | int,
        *,
        q: Optional[str] = None,
        include_answers: bool = False,
        limit: int = 100,
        offset: int = 0,
    ) -> Any:
        self._enforce(self._quiz_question_action_id("list"))
        response = await self._require_client().list_quiz_questions(
            self._coerce_quiz_id(quiz_id),
            q=q,
            include_answers=include_answers,
            limit=limit,
            offset=offset,
        )
        return _quiz_payload(response)

    async def create_question(self, quiz_id: str | int, **payload: Any) -> Any:
        # Deferred import: avoid module-scope tldw_api schema import (task-285 phase 2).
        from ..tldw_api import QuizQuestionCreateRequest

        self._enforce(self._quiz_question_action_id("detail"))
        response = await self._require_client().create_quiz_question(
            self._coerce_quiz_id(quiz_id),
            QuizQuestionCreateRequest(**payload),
        )
        return _quiz_payload(response)

    async def delete_question(
        self,
        question_id: str | int,
        *,
        expected_version: Optional[int] = None,
        hard_delete: bool = False,
        quiz_id: Optional[str | int] = None,
    ) -> bool:
        self._enforce(self._quiz_question_action_id("detail"))
        if quiz_id in {None, ""}:
            raise ValueError("quiz_id is required for server quiz question deletion.")
        result = await self._require_client().delete_quiz_question(
            self._coerce_quiz_id(quiz_id),
            int(str(question_id)),
            expected_version=expected_version,
            hard=hard_delete,
        )
        if isinstance(result, Mapping):
            return str(result.get("status") or "").strip().lower() == "deleted"
        return bool(result)

    async def start_attempt(self, quiz_id: str | int) -> Any:
        self._enforce(self._quiz_attempt_action_id("create"))
        response = await self._require_client().start_quiz_attempt(
            self._coerce_quiz_id(quiz_id)
        )
        return _quiz_payload(response)

    async def submit_attempt(
        self, attempt_id: str | int, *, answers: list[dict[str, Any]]
    ) -> Any:
        # Deferred import: avoid module-scope tldw_api schema import (task-285 phase 2).
        from ..tldw_api import QuizAttemptSubmitRequest

        self._enforce(self._quiz_attempt_action_id("observe"))
        response = await self._require_client().submit_quiz_attempt(
            self._coerce_attempt_id(attempt_id),
            QuizAttemptSubmitRequest(answers=answers),
        )
        return _quiz_payload(response)

    async def list_attempts(
        self, *, quiz_id: Optional[str | int] = None, limit: int = 100, offset: int = 0
    ) -> Any:
        self._enforce(self._quiz_attempt_action_id("observe"))
        response = await self._require_client().list_quiz_attempts(
            quiz_id=self._coerce_quiz_id(quiz_id),
            limit=limit,
            offset=offset,
        )
        return _quiz_payload(response)

    async def get_attempt(
        self,
        attempt_id: str | int,
        *,
        include_questions: bool = False,
        include_answers: bool = False,
    ) -> Any:
        self._enforce(self._quiz_attempt_action_id("observe"))
        response = await self._require_client().get_quiz_attempt(
            self._coerce_attempt_id(attempt_id),
            include_questions=include_questions,
            include_answers=include_answers,
        )
        return _quiz_payload(response)
