"""Question-provider boundaries for bounded Personal Context interviews."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

from pydantic import ValidationError
from tldw_profile_core import (
    InterviewAudience,
    InterviewPack,
    InterviewQuestion,
    InterviewTurn,
    ProfileRecord,
)

from .key_protector import ProfileLockedError
from .purge_models import (
    PersonalContextDispatchRecord,
    PersonalContextDispatchReference,
)

if TYPE_CHECKING:
    from .repository import PersonalContextRepository


class InterviewProviderError(RuntimeError):
    """Content-safe provider failure retained by the encrypted draft."""

    def __init__(self, reason_code: str) -> None:
        self.reason_code = reason_code
        super().__init__(reason_code)


@dataclass(frozen=True, slots=True)
class InterviewProviderRequest:
    """One immutable, privacy-filtered question request."""

    pack: InterviewPack
    scope_id: str
    question_attempt: int
    turns: tuple[InterviewTurn, ...] = field(default=(), repr=False)
    existing_records: tuple[ProfileRecord, ...] = field(default=(), repr=False)
    dispatch_reference: PersonalContextDispatchReference | None = field(
        default=None, repr=False
    )


class InterviewQuestionProvider(Protocol):
    """Return exactly one Shared Core-valid question."""

    provider_id: str | None
    provider_label: str
    model_id: str | None

    def next_question(self, request: InterviewProviderRequest) -> InterviewQuestion: ...


class FixedQuestionProvider:
    """Versioned local questionnaire that performs no provider call."""

    provider_id = None
    provider_label = "Fixed local questionnaire"
    model_id = None

    def __init__(self, pack: InterviewPack) -> None:
        self.pack = pack

    def next_question(self, request: InterviewProviderRequest) -> InterviewQuestion:
        if request.pack.pack_id != self.pack.pack_id:
            raise InterviewProviderError("question_pack_mismatch")
        index = request.question_attempt - 1
        try:
            return self.pack.questions[index]
        except IndexError:
            raise InterviewProviderError("question_pack_complete") from None


class ConfiguredModelQuestionProvider:
    """Pinned configured-model adapter with tools and streaming disabled."""

    def __init__(
        self,
        *,
        provider_id: str,
        provider_label: str,
        model_id: str,
        call: Callable[..., Any],
        canonical_repository: PersonalContextRepository | None = None,
    ) -> None:
        if (
            not provider_id.strip()
            or not provider_label.strip()
            or not model_id.strip()
        ):
            raise ValueError("provider identity, label, and model must be disclosed")
        self.provider_id = provider_id
        self.provider_label = provider_label
        self.model_id = model_id
        self._call = call
        self._canonical = canonical_repository

    def next_question(self, request: InterviewProviderRequest) -> InterviewQuestion:
        """Admit the captured identity through model settlement and closure."""

        from .repository import PersonalContextRepository

        if (
            not isinstance(self._canonical, PersonalContextRepository)
            or not isinstance(request, InterviewProviderRequest)
            or not isinstance(
                request.dispatch_reference, PersonalContextDispatchReference
            )
        ):
            raise InterviewProviderError("personal_context_unavailable")

        reference = request.dispatch_reference
        scope = reference.interview_scope
        if (
            reference.policy is not None
            or scope is None
            or reference.records is None
            or scope[0] != request.scope_id
            or not isinstance(request.pack, InterviewPack)
            or request.pack.audience
            is not (
                InterviewAudience.PERSONAL
                if scope[2] is None
                else InterviewAudience.WORKSPACE
            )
            or type(request.existing_records) is not tuple
            or any(
                type(record) is not ProfileRecord
                or record.profile_id != reference.owner.profile_id
                or record.scope_id != request.scope_id
                for record in request.existing_records
            )
        ):
            raise InterviewProviderError("personal_context_unavailable")
        try:
            selected = tuple(
                PersonalContextDispatchRecord(
                    record.record_id,
                    record.version_id,
                    record.scope_id,
                    record.expires_at,
                )
                for record in request.existing_records
            )
        except (TypeError, ValueError):
            raise InterviewProviderError("personal_context_unavailable") from None
        if selected != reference.records:
            raise InterviewProviderError("personal_context_unavailable")

        messages = [
            {
                "role": "system",
                "content": (
                    "Ask exactly one Personal Context interview question. "
                    "Return only the requested structured object. Do not request "
                    "credentials or secrets. The required JSON Schema is: "
                    + json.dumps(
                        InterviewQuestion.model_json_schema(),
                        ensure_ascii=True,
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "audience": request.pack.audience.value,
                        "coverage_topics": request.pack.coverage_topics,
                        "question_attempt": request.question_attempt,
                        "prior_turns": [
                            turn.model_dump(mode="json") for turn in request.turns
                        ],
                        "eligible_existing_records": [
                            record.model_dump(mode="json")
                            for record in request.existing_records
                        ],
                    },
                    ensure_ascii=True,
                    sort_keys=True,
                    separators=(",", ":"),
                ),
            },
        ]
        try:
            with self._canonical.dispatch_sync(request.dispatch_reference):
                response = self._call(
                    api_endpoint=self.provider_id,
                    model=self.model_id,
                    messages_payload=messages,
                    tools=None,
                    streaming=False,
                    response_format={"type": "json_object"},
                )
                try:
                    raw = response
                    if isinstance(raw, str):
                        raw = json.loads(raw)
                    elif isinstance(raw, dict) and "content" in raw:
                        content = raw["content"]
                        raw = (
                            json.loads(content) if isinstance(content, str) else content
                        )
                    elif isinstance(raw, dict) and "choices" in raw:
                        choices = raw["choices"]
                        if not isinstance(choices, list) or not choices:
                            raise ValueError("empty provider choices")
                        choice = choices[0]
                        if not isinstance(choice, dict) or not isinstance(
                            choice.get("message"), dict
                        ):
                            raise ValueError("invalid provider choice")
                        content = choice["message"].get("content")
                        raw = (
                            json.loads(content) if isinstance(content, str) else content
                        )
                    return InterviewQuestion.model_validate(raw)
                finally:
                    close = getattr(response, "close", None)
                    if callable(close):
                        close()
        except ProfileLockedError:
            raise InterviewProviderError("personal_context_unavailable") from None
        except (json.JSONDecodeError, TypeError, ValueError, ValidationError):
            raise InterviewProviderError("invalid_question") from None
        except Exception:  # noqa: BLE001 - vendor adapter failures must stay content-safe.
            raise InterviewProviderError("provider_unavailable") from None
