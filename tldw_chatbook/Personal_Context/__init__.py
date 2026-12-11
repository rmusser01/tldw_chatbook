"""Encrypted local Personal Context persistence."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from .crypto import EncryptedEnvelope, EnvelopeCipher
from .context_service import (
    ProfileContextRequest,
    ProfileContextService,
    ProfileContextSnapshot,
)
from .key_protector import (
    InMemoryProfileKeyProtector,
    InterviewPassphraseKeyProtector,
    KeyringProfileKeyProtector,
    PassphraseProfileKeyProtector,
    ProfileKeyMaterial,
    ProfileKeyProtector,
    ProfileLockedError,
)
from .repository import PersonalContextRepository
from .runtime_policy import AgentAuthority, PersonalContextAuthorityError
from .service import (
    AuthorizedProfileContextView,
    PersonalContextSettingsSnapshot,
    PersonalContextService,
    ProfileConflictError,
    ProfileKeyCollisionError,
    ProfileOperationalStatus,
    RecordMutation,
    SettingsScopeSnapshot,
)

if TYPE_CHECKING:
    from .interview_coordinator import (
        InterviewCommitOutcomeUnknownError,
        InterviewCommitReceipt,
        InterviewSession,
        ProfileInterviewCoordinator,
    )
    from .interview_diff import InterviewDiff, InterviewDiffChange, build_interview_diff
    from .interview_draft_repository import (
        InterviewDraftConflictError,
        InterviewDraftExpiredError,
        InterviewDraftRepository,
        StoredInterviewDraft,
    )
    from .interview_provider import (
        ConfiguredModelQuestionProvider,
        FixedQuestionProvider,
        InterviewProviderError,
        InterviewProviderRequest,
        InterviewQuestionProvider,
    )


_INTERVIEW_EXPORTS = {
    "ConfiguredModelQuestionProvider": "interview_provider",
    "FixedQuestionProvider": "interview_provider",
    "InterviewCommitOutcomeUnknownError": "interview_coordinator",
    "InterviewCommitReceipt": "interview_coordinator",
    "InterviewDiff": "interview_diff",
    "InterviewDiffChange": "interview_diff",
    "InterviewDraftConflictError": "interview_draft_repository",
    "InterviewDraftExpiredError": "interview_draft_repository",
    "InterviewDraftRepository": "interview_draft_repository",
    "InterviewProviderError": "interview_provider",
    "InterviewProviderRequest": "interview_provider",
    "InterviewQuestionProvider": "interview_provider",
    "InterviewSession": "interview_coordinator",
    "ProfileInterviewCoordinator": "interview_coordinator",
    "StoredInterviewDraft": "interview_draft_repository",
    "build_interview_diff": "interview_diff",
}


__all__ = [
    "EncryptedEnvelope",
    "EnvelopeCipher",
    "InMemoryProfileKeyProtector",
    "InterviewPassphraseKeyProtector",
    "InterviewCommitOutcomeUnknownError",
    "InterviewCommitReceipt",
    "InterviewDiff",
    "InterviewDiffChange",
    "InterviewDraftConflictError",
    "InterviewDraftExpiredError",
    "InterviewDraftRepository",
    "InterviewProviderError",
    "InterviewProviderRequest",
    "InterviewQuestionProvider",
    "InterviewSession",
    "KeyringProfileKeyProtector",
    "PassphraseProfileKeyProtector",
    "AgentAuthority",
    "AuthorizedProfileContextView",
    "PersonalContextAuthorityError",
    "PersonalContextRepository",
    "PersonalContextSettingsSnapshot",
    "PersonalContextService",
    "ProfileContextRequest",
    "ProfileContextService",
    "ProfileContextSnapshot",
    "ProfileConflictError",
    "ProfileKeyCollisionError",
    "ProfileKeyMaterial",
    "ProfileKeyProtector",
    "ProfileLockedError",
    "ProfileOperationalStatus",
    "ProfileInterviewCoordinator",
    "RecordMutation",
    "SettingsScopeSnapshot",
    "StoredInterviewDraft",
    "ConfiguredModelQuestionProvider",
    "FixedQuestionProvider",
    "build_interview_diff",
]


def __getattr__(name: str) -> Any:
    """Import the interview implementation when its public name is requested."""
    module_name = _INTERVIEW_EXPORTS.get(name)
    if module_name is not None:
        value = getattr(import_module("." + module_name, __name__), name)
        globals()[name] = value
        return value
    if name in _INTERVIEW_EXPORTS.values():
        return import_module("." + name, __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()).union(__all__, _INTERVIEW_EXPORTS.values()))
