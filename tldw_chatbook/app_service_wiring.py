"""TldwCli service composition through ServiceWiringMixin.

Service builders, lazy properties and wiring resolve names in this module.
Patch defining helpers and service classes here; patch app.py too when it reads
the same name. TldwCli mixes this class before App and re-exports public helpers.
Tests/Architecture/test_app_extracted_patch_targets.py guards moved patch targets."""

from . import (
    app_calendar_wiring as _calendar_wiring,
    app_collections_wiring as _collections_wiring,
    app_skill_wiring as _skill_wiring,
)

from .app_skill_wiring import (
    _disabled_builtin_skills,  # noqa: F401 - retained original importing/patch slot
    _read_app_disabled_builtin_skills,  # noqa: F401 - read by _build_local_skills_stack through this module
    _capture_console_skill_trust_source,  # noqa: F401 - retained original importing/patch slot
    _capture_console_skill_trust_preparation,  # noqa: F401 - retained original importing/patch slot
    _prepare_console_skill_trust_service,  # noqa: F401 - retained original importing/patch slot
    _ConsoleSkillTrustSource,  # noqa: F401 - retained original importing/patch slot
)

from .app_collections_wiring import (
    _external_reference_payload_id,  # noqa: F401 - retained original importing/patch slot
    _external_reference_failure_reason,  # noqa: F401 - retained original importing/patch slot
    _collections_reference_authority_kind,  # noqa: F401 - retained original importing/patch slot
    _resolve_collections_media_reference,  # noqa: F401 - retained original importing/patch slot
    _resolve_collections_note_reference,  # noqa: F401 - retained original importing/patch slot
    _extract_collections_article,  # noqa: F401 - retained original importing/patch slot
    _capture_deferred_collections_setup,  # noqa: F401 - retained original importing/patch slot
    _require_collections_setup_current,  # noqa: F401 - retained original importing/patch slot
    _build_deferred_collections_capture_parts,  # noqa: F401 - retained original importing/patch slot
    _initialize_deferred_collections_capture,  # noqa: F401 - retained original importing/patch slot
    _retire_deferred_collections_capture,  # noqa: F401 - retained original importing/patch slot
    _collections_capture_scope,  # noqa: F401 - retained original importing/patch slot
    _collections_capture_parts,  # noqa: F401 - retained original importing/patch slot
    _local_collections_capture_service,  # noqa: F401 - retained original importing/patch slot
    _publish_collections_capture_parts,  # noqa: F401 - retained original importing/patch slot
    _DeferredCollectionsCaptureScope,  # noqa: F401 - retained original importing/patch slot
    _CollectionsSetupObsolete,  # noqa: F401 - retained original importing/patch slot
)

import asyncio
import contextlib
import functools  # noqa: F401 - retained original importing/patch slot
import hashlib  # noqa: F401 - retained original importing/patch slot
import inspect
import os
import threading
import time
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, Iterable, Mapping  # noqa: UP035

from loguru import logger
from textual.app import ScreenStackError
from textual.worker import Worker

from tldw_chatbook.Actor_Packs.activation import ActorPackActivationService
from tldw_chatbook.Actor_Packs.controller import ActorPackExportController
from tldw_chatbook.Actor_Packs.creation import ActorPackCreationService
from tldw_chatbook.Actor_Packs.export import ActorPackExportService
from tldw_chatbook.Actor_Packs.import_controller import ActorPackImportController
from tldw_chatbook.Actor_Packs.importer import (
    ActorPackImportError,
    ActorPackImportService,
)
from tldw_chatbook.Actor_Packs.persona_coordinator import PersonaActorPackCoordinator
from tldw_chatbook.Actor_Packs.repository import ActorPackRepository
from tldw_chatbook.Audio_Services_Interop import (
    AudioServicesScopeService,
    LocalAudioServicesService,
    ServerAudioServicesService,
)
from tldw_chatbook.Auth_Account_Interop import (
    AuthAccountScopeService,
    ServerAuthAccountService,
)
from tldw_chatbook.Character_Chat.character_persona_scope_service import (
    CharacterPersonaScopeService,
)
from tldw_chatbook.Character_Chat.chat_dictionary_scope_service import (
    ChatDictionaryScopeService,
)
from tldw_chatbook.Character_Chat.server_character_persona_service import (
    ServerCharacterPersonaService,
)
from tldw_chatbook.Character_Chat.server_chat_dictionary_service import (
    ServerChatDictionaryService,
)
from tldw_chatbook.Chat.chat_conversation_scope_service import (
    ChatConversationScopeService,
)
from tldw_chatbook.Chat.citation_artifact_ownership import (
    CitationArtifactOwnershipCoordinator,
)
from tldw_chatbook.Chat.citation_service_factory import (
    build_local_citation_conversation_service,
)
from tldw_chatbook.Chat.conversation_local_marks_service import (
    ConversationLocalMarksService,
)
from tldw_chatbook.Chat.server_chat_conversation_service import (
    ServerChatConversationService,
)
from tldw_chatbook.Chat_Grammars_Interop import (
    ChatGrammarsScopeService,
    LocalChatGrammarsService,
    ServerChatGrammarsService,
)
from tldw_chatbook.Chatbooks import LocalChatbookService, ServerChatbookService
from tldw_chatbook.Claims_Interop import ClaimsScopeService, ServerClaimsService
from tldw_chatbook.Collections_Interop import (
    CollectionsFeedsScopeService,  # noqa: F401 - retained original importing/patch slot
    ServerCollectionsFeedsService,  # noqa: F401 - retained original importing/patch slot
)
from tldw_chatbook.Companion_Interop import (
    CompanionScopeService,
    ServerCompanionService,
)
from tldw_chatbook.config import (
    CLI_APP_CLIENT_ID,
    LOCAL_PROVIDERS,
    coerce_bool_setting,
    get_chachanotes_db_path,
    get_cli_setting,
    get_dreams_db_path,
    get_library_collections_db_path,  # noqa: F401 - retained original importing/patch slot
    get_media_db_path,
    get_notes_sync_recovery_capacity_bytes,
    get_notes_sync_state_db_path,
    get_notes_sync_watcher_intervals,
    get_notifications_db_path,
    get_prompts_db_path,
    get_research_db_path,
    get_scheduled_tasks_db_path,
    get_subscriptions_db_path,
    get_user_data_dir,
    get_workspaces_db_path,
    get_writing_db_path,
)
from tldw_chatbook.DB.Library_Collections_DB import LibraryCollectionsDB  # noqa: F401 - retained original importing/patch slot
from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
from tldw_chatbook.Evals.eval_orchestrator import EvaluationOrchestrator
from tldw_chatbook.Evaluations_Interop import (
    EvaluationScopeService,
    LocalEvaluationsService,
    ServerEvaluationsService,
)
from tldw_chatbook.External_Connectors_Interop import (
    ConnectorsScopeService,
    ServerConnectorsService,
)
from tldw_chatbook.Feedback_Interop import (
    FeedbackScopeService,
    LocalFeedbackService,
    ServerFeedbackService,
)
from tldw_chatbook.Home.active_work_adapter import (
    LocalNotificationHomeActiveWorkAdapter,
)

# TASK-21107 / TASK-21239: Kanban_Interop is deliberately NOT imported at
# module scope. `server_kanban_service.py`'s module-level 31-name import
# from `..tldw_api` forces the 76-pydantic-model `kanban_schemas` module
# through the package's otherwise-lazy PEP-562 facade, and the subsystem
# has zero in-app consumers -- so both its construction and its import are
# deferred to first property access (see the `kanban_scope_service`
# property below).
from tldw_chatbook.Library import LocalLibraryCollectionsService  # noqa: F401 - retained original importing/patch slot
from tldw_chatbook.Library.library_local_rag_search_service import (
    LibraryLocalRagSearchService,
)
from tldw_chatbook.LLM_Provider_Catalog import (
    LLMProviderCatalogScopeService,
    LocalLLMProviderCatalogService,
    ServerLLMProviderCatalogService,
)
from tldw_chatbook.MCP.local_control_service import LocalMCPControlService
from tldw_chatbook.MCP.local_store import LocalMCPStore
from tldw_chatbook.MCP.server_target_store import ConfiguredServerTargetStore
from tldw_chatbook.MCP.server_unified_service import ServerUnifiedMCPService
from tldw_chatbook.MCP.unified_context_store import UnifiedMCPContextStore
from tldw_chatbook.MCP.unified_control_plane_service import (
    UnifiedMCPControlPlaneService,
)
from tldw_chatbook.MCP_Governance_Interop import (
    MCPGovernanceScopeService,
    ServerMCPGovernanceService,
)
from tldw_chatbook.Media.media_reading_scope_service import MediaReadingBackend  # noqa: F401 - retained original importing/patch slot
from tldw_chatbook.Meetings_Interop import MeetingsScopeService, ServerMeetingsService
from tldw_chatbook.Notes.notes_scope_service import ScopeType
from tldw_chatbook.Notifications import (
    ClientNotificationsDB,
    ClientNotificationsService,
    NotificationDispatchService,
    NotificationsScopeService,
    ServerNotificationsService,
)
from tldw_chatbook.Outputs_Interop import OutputsScopeService, ServerOutputsService
from tldw_chatbook.Personalization_Interop import (
    PersonalizationScopeService,
    ServerPersonalizationService,
)
from tldw_chatbook.Prompt_Management import (
    LocalPromptService,
    PromptChatbookScopeService,
    ServerPromptService,
)
from tldw_chatbook.Prompt_Management import Prompts_Interop as prompts_interop
from tldw_chatbook.Prompt_Studio_Interop import (
    PromptStudioScopeService,
    ServerPromptStudioService,
)
from tldw_chatbook.RAG_Admin.local_rag_admin_service import LocalRAGAdminService
from tldw_chatbook.RAG_Admin.rag_admin_scope_service import RAGAdminScopeService
from tldw_chatbook.RAG_Admin.server_rag_admin_service import ServerRAGAdminService
from tldw_chatbook.RAG_Search.semantic_availability import (
    cache_app_rag_service,
    current_app_rag_service,
)
from tldw_chatbook.Research_Interop import (
    LocalResearchSearchService,
    LocalResearchService,
    ResearchScopeService,
    ResearchSearchScopeService,
    ServerResearchSearchService,
    ServerResearchService,
)
from tldw_chatbook.Research_Workspace.paste_staging import ResearchPasteStagingStore
from tldw_chatbook.Research_Workspace.source_association import (
    ResearchSourceAssociationCoordinator,
    ResearchSourceAssociationScheduler,
)
from tldw_chatbook.Research_Workspace.source_operation_store import (
    ResearchSourceOperationStore,
)
from tldw_chatbook.Research_Workspace.source_readiness import (
    ResearchSourceReadinessCoordinator,
)
from tldw_chatbook.runtime_policy.bootstrap import build_runtime_api_client
from tldw_chatbook.runtime_policy.server_capabilities import (
    ActiveServerCapabilityService,
)
from tldw_chatbook.runtime_policy.server_context import (
    RuntimeServerContextProvider,
    default_server_credential_profile_id,
)
from tldw_chatbook.runtime_policy.server_credentials import (
    CredentialStoreUnavailable,
    UnavailableServerCredentialStore,
    build_default_server_credential_store,
)
from tldw_chatbook.runtime_policy.server_event_scope import (
    event_principal_id_from_active_context,  # noqa: F401 - retained original importing/patch slot
)
from tldw_chatbook.Scheduling.constants import (
    HANDLER_TIMEOUT_SECONDS,
    MISSED_FIRE_GRACE_SECONDS,
    SCHEDULER_POLL_INTERVAL_SECONDS,
)
from tldw_chatbook.Scheduling.db.scheduled_tasks_db import ScheduledTasksDB
from tldw_chatbook.Scheduling.scheduler.handlers.briefing_handler import (
    BriefingJobHandler,
)
from tldw_chatbook.Scheduling.scheduler.handlers.reminder_handler import ReminderHandler
from tldw_chatbook.Scheduling.scheduler.handlers.watchlist_check_handler import (
    WatchlistCheckHandler,
)
from tldw_chatbook.Scheduling.scheduler.loop import Handler, SchedulerLoop
from tldw_chatbook.Scheduling.services.briefing_projection import BriefingProjection
from tldw_chatbook.Scheduling.services.scheduling_service import SchedulingService
from tldw_chatbook.Scheduling.services.server_client import SchedulingServerClient
from tldw_chatbook.Scheduling.services.watchlist_projection import WatchlistProjection
from tldw_chatbook.Server_Runtime_Interop import (
    ServerRuntimeScopeService,
    ServerRuntimeService,
)
from tldw_chatbook.Sharing_Interop import ServerSharingService, SharingScopeService
from tldw_chatbook.Skills_Interop import (
    LocalSkillsService,  # noqa: F401 - retained original importing/patch slot
    ServerSkillsService,  # noqa: F401 - retained original importing/patch slot
    SkillsScopeService,  # noqa: F401 - retained original importing/patch slot
    SkillTrustService,  # noqa: F401 - retained original importing/patch slot
    default_local_skills_store_dir,  # noqa: F401 - retained original importing/patch slot
)
from tldw_chatbook.Skills_Interop.skill_trust_store import (
    MARKER_FILENAME as _SKILL_TRUST_MARKER_FILENAME,  # noqa: F401 - retained original importing/patch slot
)
from tldw_chatbook.Skills_Interop.skill_trust_store import (
    SkillTrustStore,  # noqa: F401 - retained original importing/patch slot
    build_default_skill_trust_key_cache,  # noqa: F401 - retained original importing/patch slot
    build_skill_trust_marker_store_with_fallback,  # noqa: F401 - retained original importing/patch slot
    default_trust_store_dir,  # noqa: F401 - retained original importing/patch slot
    skill_trust_account_scope,  # noqa: F401 - retained original importing/patch slot
)
from tldw_chatbook.Study_Interop import (
    LocalQuizService,
    LocalStudyService,
    QuizScopeService,
    ServerQuizService,
    ServerStudyService,
    StudyScopeService,
)
from tldw_chatbook.Subscriptions import (
    LocalWatchlistsService,
    ServerWatchlistsService,
    WatchlistScopeService,
)
from tldw_chatbook.Subscriptions.watchlist_bundle_service import WatchlistBundleService
from tldw_chatbook.Sync_Interop import (
    LocalFirstSyncService,
    ManualSyncControlService,
    ServerSyncService,
    SyncRestoreService,
    SyncScopeService,
)
from tldw_chatbook.Text2SQL_Interop import ServerText2SQLService, Text2SQLScopeService
from tldw_chatbook.Tools_Interop import ServerToolsService, ToolsScopeService
from tldw_chatbook.Translation_Interop import (
    ServerTranslationService,
    TranslationScopeService,
)
from tldw_chatbook.User_Governance_Interop import (
    ServerUserGovernanceService,
    UserGovernanceScopeService,
)
from tldw_chatbook.Voice_Assistant_Interop import (
    ServerVoiceAssistantService,
    VoiceAssistantScopeService,
)
from tldw_chatbook.Web_Clipper_Interop import (
    ServerWebClipperService,
    WebClipperScopeService,
)
from tldw_chatbook.Web_Scraping_Interop import (
    ServerWebScrapingService,
    WebScrapingScopeService,
)
from tldw_chatbook.Workspaces import (
    ChangeReviewConsentService,
    DeferredWorkspaceToolProfileGuard,
    LocalWorkspaceRegistryService,
)
from tldw_chatbook.Writing_Interop import (
    LocalWritingService,
    ServerWritingService,
    WritingScopeService,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from tldw_chatbook.TTS.audio_output_ownership import AudioOutputOwnership
    from tldw_chatbook.app_services import ApplicationServices
    from tldw_chatbook.Library.collections_capture_models import (
        ExternalMediaReference,  # noqa: F401 - retained original importing/patch slot
        ExternalNoteReference,  # noqa: F401 - retained original importing/patch slot
        ExternalReferenceAvailability,  # noqa: F401 - retained original importing/patch slot
    )
    from tldw_chatbook.Notes.notes_sync_runtime import NotesSyncRuntimeOwner
    from tldw_chatbook.Terminal.backend import TerminalBackend
    from tldw_chatbook.Terminal.session_manager import TerminalSessionManager
    from tldw_chatbook.UI.Library_Modules.library_note_import_controller import (
        LibraryNoteImportController,
    )
    from tldw_chatbook.tldw_api import MCPUnifiedClient
else:
    TerminalBackend = Any


class _TldwCliClassProxy:
    """Stand-in for ``TldwCli`` in the moved bodies.

    A few bodies call ``TldwCli.<method>(owner)`` on purpose, so fakes and
    class-level patches take effect. ``tldw_chatbook.app`` imports this module
    before it defines ``TldwCli``, so the class is looked up on each use.
    """

    def __getattr__(self, name: str) -> Any:
        from tldw_chatbook.app import TldwCli as app_class

        return getattr(app_class, name)


TldwCli = _TldwCliClassProxy()


def _read_app_raw_cli_permitted(app: object) -> bool:
    """Read the latest app config and accept only the literal boolean true."""
    config = getattr(app, "app_config", None)
    if not isinstance(config, Mapping):
        return False
    console = config.get("console")
    return isinstance(console, Mapping) and console.get("raw_cli_permitted") is True


def _build_terminal_backend() -> "TerminalBackend":
    """Build the supported platform backend without eager platform imports."""
    if os.name != "posix":
        raise OSError("persistent Terminal backend unavailable")
    from tldw_chatbook.Terminal.posix_backend import PosixTerminalBackend

    return PosixTerminalBackend()


def _active_notes_sync_server_profile_id(app: Any) -> str:
    """Return the authoritative server profile eligible for Notes Sync.

    Args:
        app: Application composition owner.

    Returns:
        Active server profile identity, or an empty string for local runtime.
    """

    runtime_state = getattr(getattr(app, "runtime_policy", None), "state", None)
    server_is_authoritative = runtime_state is None or (
        getattr(runtime_state, "active_source", None) == "server"
    )
    if not server_is_authoritative:
        return ""
    return str(
        getattr(app, "active_server_id", None)
        or getattr(runtime_state, "active_server_id", None)
        or ""
    ).strip()


class _DeferredNotesSyncFacade:
    """Load deferred Notes organization wiring on first real collaborator use.

    Args:
        app: Application composition owner.
        target_path: Attribute path to the real collaborator after wiring.
        lock: Shared re-entrant lock for the facade group.
    """

    def __init__(
        self,
        app: Any,
        target_path: tuple[str, ...],
        lock: Any,
    ) -> None:
        self._app = app
        self._target_path = target_path
        self._lock = lock

    def _target(self) -> Any:
        with self._lock:
            _wire_notes_sync_services(self._app)
            target = self._app
            for attribute in self._target_path:
                target = getattr(target, attribute, None)
            if target is None or target is self:
                raise RuntimeError("notes_organization_sync_unavailable")
            return target

    def __getattr__(self, attribute: str) -> Any:
        return getattr(self._target(), attribute)


def _install_deferred_notes_sync_facades(app: Any) -> bool:
    """Protect the post-ready delay with first-use Notes Sync wiring.

    Args:
        app: Application composition owner whose collaborators are deferred.

    Returns:
        True when deferred facades are installed or already active.
    """

    if not _active_notes_sync_server_profile_id(app):
        return False
    notes_scope_service = getattr(app, "notes_scope_service", None)
    if (
        getattr(app, "chachanotes_db", None) is None
        or getattr(app, "sync_state_repository", None) is None
        or notes_scope_service is None
    ):
        return False
    current = getattr(app, "notes_organization_sync_service", None)
    if current is not None:
        return isinstance(current, _DeferredNotesSyncFacade)

    lock = threading.RLock()
    repository = _DeferredNotesSyncFacade(
        app,
        ("notes_organization_repository",),
        lock,
    )
    service = _DeferredNotesSyncFacade(
        app,
        ("notes_organization_sync_service",),
        lock,
    )
    producer = _DeferredNotesSyncFacade(
        app,
        ("notes_scope_service", "sync_v2_notes_producer"),
        lock,
    )
    app.notes_organization_repository = repository
    app.notes_organization_sync_service = service
    notes_scope_service.sync_v2_notes_producer = producer
    notes_scope_service.organization_sync_service = service
    local_notes = getattr(notes_scope_service, "local_notes_service", None)
    if local_notes is not None:
        local_notes.organization_sync_service = service
    local_chat = getattr(app, "local_chat_conversation_service", None)
    if local_chat is not None:
        local_chat.organization_sync_service = service
    local_first = getattr(app, "local_first_sync_service", None)
    if local_first is not None:
        local_first.notes_organization_repository = repository
        local_first.notes_organization_sync_service = service
    restore = getattr(app, "sync_restore_service", None)
    if restore is not None:
        restore.notes_organization_repository = repository
    manual = getattr(app, "manual_sync_control_service", None)
    if manual is not None:
        manual.notes_organization_sync_service = service
        manual.notes_repository = repository
    return True


def _notes_sync_state_db_has_configured_roots(state_path: Any) -> bool:
    """Whether the notes-sync state DB on disk carries real configuration.

    TASK-21240: the TASK-21112 start gate's second clause was a bare
    ``state_path.exists()``, which an ABANDONED first-time setup satisfies
    forever -- opening setup force-starts the runtime (creating and
    schema-initializing the file), and abandoning it without configuring a
    sync directory leaves an empty store that re-arms the gate on every
    subsequent boot. The honest evidence is a configured ROOT in
    ``notes_sync_roots``.

    Use the notes owner for read-only SELECTs, without creating or migrating
    the database; its private-path and permission checks still apply. Corrupt
    or unopenable stores raise so callers attempt normal runtime startup.

    Args:
        state_path: The state DB path from ``get_notes_sync_state_db_path()``.

    Returns:
        True when at least one sync root is configured; False when the file
        is absent, schema-only (the abandoned-setup case), or missing the
        roots table entirely.
    """
    from pathlib import Path as _Path

    path = _Path(state_path)
    if not path.exists():
        return False
    import sqlite3

    from tldw_chatbook.Notes.notes_device_state_store import NotesDeviceStateStore

    connection = NotesDeviceStateStore(path)._connect(read_only=True, must_exist=True)
    try:
        row = connection.execute("SELECT 1 FROM notes_sync_roots LIMIT 1").fetchone()
    except sqlite3.OperationalError:
        # No such table: a store whose schema never reached root creation.
        return False
    finally:
        connection.close()
    return row is not None


def _task_ended_without_result(task: "asyncio.Task[None]") -> bool:
    from .Notes.notes_sync_startup import _task_ended_without_result as delegated

    return delegated(task)


def _owner_still_starting(owner: Any) -> bool:
    from .Notes.notes_sync_startup import _owner_still_starting as delegated

    return delegated(owner)


async def _await_notes_sync_start(pending: Any) -> None:
    from .Notes.notes_sync_startup import _await_notes_sync_start as delegated

    return await delegated(pending)


def _notes_sync_boot_start_evidence(app: Any) -> bool:
    """The TASK-21112 start gate, shared by start() and boot construction.

    TASK-21247: the same predicate that decides whether the runtime should
    START now also decides whether ``on_mount`` may CONSTRUCT it -- reading
    the lazy property unconditionally relocated the ~15-module construction
    chain from boot to just before first paint, paying it on every boot
    including zero-profile ones. Both call sites must evaluate the SAME
    evidence or construction and start drift apart.

    Exceptions propagate: a broken probe must fail OPEN (a full start
    attempt), never silently disable a configured user's sync -- the
    runtime's ``_start_once`` catches and does exactly that, and the boot
    caller wraps this the same way.

    Args:
        app: The ``TldwCli`` (or harness double) carrying ``app_config``.

    Returns:
        True when configuration evidence exists (legacy ``[notes]``
        sync-directory key, or a configured root in the on-disk state DB).
    """
    from tldw_chatbook.Notes.notes_sync_legacy import (
        legacy_sync_directory_configured,
    )

    if legacy_sync_directory_configured(app.app_config):
        return True
    return _notes_sync_state_db_has_configured_roots(get_notes_sync_state_db_path())


def _wire_notes_sync_services(app: Any) -> None:
    """Finish Notes Sync composition after both SQLite owners exist."""

    from tldw_chatbook.Notes.agent_lessons import initialize_agent_lessons_folder
    from tldw_chatbook.Notes.notes_organization_repository import (
        NotesOrganizationRepository,
    )
    from tldw_chatbook.Sync_Interop.notes_organization_sync_service import (
        NotesOrganizationSyncService,
    )
    from tldw_chatbook.Sync_Interop.notes_outbox_producer import (
        NotesSyncV2OutboxProducer,
    )

    notes_db = getattr(app, "chachanotes_db", None)
    state_repository = getattr(app, "sync_state_repository", None)
    notes_scope_service = getattr(app, "notes_scope_service", None)
    active_server_profile_id = _active_notes_sync_server_profile_id(app)
    if not active_server_profile_id:
        app.notes_organization_repository = None
        app.notes_organization_sync_service = None
        if notes_scope_service is not None:
            notes_scope_service.organization_sync_service = None
        local_notes = getattr(notes_scope_service, "local_notes_service", None)
        if local_notes is not None:
            local_notes.organization_sync_service = None
        local_chat = getattr(app, "local_chat_conversation_service", None)
        if local_chat is not None:
            local_chat.organization_sync_service = None
        local_first = getattr(app, "local_first_sync_service", None)
        if local_first is not None:
            local_first.notes_organization_repository = None
            local_first.notes_organization_sync_service = None
        restore = getattr(app, "sync_restore_service", None)
        if restore is not None:
            restore.notes_organization_repository = None
        manual = getattr(app, "manual_sync_control_service", None)
        if manual is not None:
            manual.notes_organization_sync_service = None
            manual.notes_repository = None
        if notes_db is not None:
            initialize_agent_lessons_folder(
                notes_db,
                scope_mode="local_only",
                profile_id="local",
                dataset_id="local",
            )
        return
    if notes_db is None or state_repository is None or notes_scope_service is None:
        return
    repository = getattr(app, "notes_organization_repository", None)
    if isinstance(repository, _DeferredNotesSyncFacade):
        repository = None
    if (
        repository is None
        or getattr(repository, "db", None) is not notes_db
        or getattr(repository, "server_profile_id", None) != active_server_profile_id
    ):
        repository = NotesOrganizationRepository(
            notes_db,
            server_profile_id=active_server_profile_id,
        )
    producer = NotesSyncV2OutboxProducer(
        state_repository=state_repository,
        dataset_keys=getattr(app, "sync_v2_dataset_keys", {}),
        notes_db=notes_db,
    )
    organization_service = NotesOrganizationSyncService(
        notes_repository=repository,
        state_repository=state_repository,
        notes_producer=producer,
    )
    app.notes_organization_repository = repository
    app.notes_organization_sync_service = organization_service
    notes_scope_service.sync_v2_notes_producer = producer
    notes_scope_service.organization_sync_service = organization_service
    local_notes = getattr(notes_scope_service, "local_notes_service", None)
    if local_notes is not None:
        local_notes.organization_sync_service = organization_service
    local_chat = getattr(app, "local_chat_conversation_service", None)
    if local_chat is not None:
        local_chat.organization_sync_service = organization_service
    local_first = getattr(app, "local_first_sync_service", None)
    if local_first is not None:
        local_first.notes_organization_repository = repository
        local_first.notes_organization_sync_service = organization_service
    restore = getattr(app, "sync_restore_service", None)
    if restore is not None:
        restore.notes_organization_repository = repository
    manual = getattr(app, "manual_sync_control_service", None)
    if manual is not None:
        manual.notes_organization_sync_service = organization_service
        manual.notes_repository = repository

    for profile in state_repository.list_sync_v2_profile_states():
        dataset_id = str(profile.get("dataset_id") or "")
        if (
            profile.get("server_profile_id") != active_server_profile_id
            or profile.get("profile_mode") != "local_first"
            or not dataset_id
        ):
            continue
        seed = (
            notes_db.get_connection()
            .execute(
                "SELECT state FROM agent_lessons_seed_state WHERE profile_id = ? "
                "AND dataset_id = ?",
                (active_server_profile_id, dataset_id),
            )
            .fetchone()
        )
        if seed is not None and seed["state"] != "unknown":
            organization_service.initialize_agent_lessons_seed(
                server_profile_id=active_server_profile_id,
                dataset_id=dataset_id,
            )


def _collections_setup_sources_current(sources):
    import inspect
    import sys

    for namespace, entries in sources:
        module = sys.modules.get(namespace["__name__"])
        if module is None or vars(module) is not namespace:
            return False
        for owner, name, expected, records in entries:
            actual = (
                owner.get(name)
                if type(owner) is dict  # exact stock compatibility boundary
                else inspect.getattr_static(owner, name, None)
            )
            if actual is not expected:
                return False
            for (
                function,
                code,
                defining,
                defaults,
                keywords,
                items,
                closure,
                cells,
                wrapped,
            ) in records:
                defining_module = sys.modules.get(defining["__name__"])
                if (
                    defining_module is None
                    or vars(defining_module) is not defining
                    or function.__code__ is not code
                    or function.__globals__ is not defining
                    or function.__defaults__ is not defaults
                    or function.__kwdefaults__ is not keywords
                    or len(keywords or {}) != len(items)
                    or any(
                        key not in (keywords or {}) or keywords[key] is not value
                        for key, value in items
                    )
                    or function.__closure__ is not closure
                    or any(cell.cell_contents is not value for cell, value in cells)
                    or vars(function).get("__wrapped__") is not wrapped
                ):
                    return False
    return True


class ServiceWiringMixin(
    _skill_wiring.SkillServiceWiringMixin,
    _collections_wiring.CollectionsServiceWiringMixin,
    _calendar_wiring.CalendarServiceWiringMixin,
):
    """TldwCli's service composition (clusters C, E and O; TASK-33011).

    A plain mixin: ``TldwCli.__init__`` still runs the ``_wire_*`` methods
    through ``self``, and it lists this class before ``App`` in its bases.
    """

    services: "ApplicationServices"

    @property
    def audio_output(self) -> "AudioOutputOwnership":
        """Return this app's loop-local output admission coordinator."""
        owner = vars(self).get("_audio_output")
        if owner is None:
            from tldw_chatbook.TTS.audio_output_ownership import (
                AudioOutputOwnership,
                OutputClosed,
            )

            if any(
                vars(self).get(flag)
                for flag in ("_audio_output_closed", "_shutting_down", "_exit")
            ):
                raise OutputClosed("Audio output admission has closed")
            owner = self._audio_output = AudioOutputOwnership()
        return owner

    @property
    def terminal_session_manager(self) -> "TerminalSessionManager":
        """Return the single app-owned Terminal manager, creating it on use.

        Returns:
            The app-owned terminal session manager.
        """

        manager = self._terminal_session_manager
        if manager is not None:
            return manager
        with self._terminal_session_manager_lock:
            manager = self._terminal_session_manager
            if manager is None:
                from tldw_chatbook.Terminal.session_manager import (
                    TerminalSessionManager,
                )

                manager = TerminalSessionManager(
                    lambda: _read_app_raw_cli_permitted(self),
                    _build_terminal_backend,
                )
                self._terminal_session_manager = manager
        return manager

    @terminal_session_manager.setter
    def terminal_session_manager(self, manager: Any) -> None:
        """Replace the app-owned manager for lifecycle tests and adapters.

        Args:
            manager: Replacement terminal session manager.
        """

        self._terminal_session_manager = manager

    def _timed_init_task(self, task_name: str, func: Callable[..., Any], *args: Any):
        """Run one phase-3 initializer and record how long IT took.

        Args:
            task_name: Key under which the duration is recorded in
                ``self._startup_parallel_tasks``.
            func: The initializer to run.
            *args: Positional arguments forwarded to ``func``.

        Returns:
            Whatever ``func`` returns.

        The timing is taken on the worker thread, around the call itself, so
        it survives however long the future then sits completed before
        ``as_completed`` yields it (TASK-21111). Recorded in a ``finally`` so
        a failing task is timed too. ``dict`` item assignment is atomic under
        the GIL and each task writes a distinct key, so no lock is needed.
        """
        task_start = time.perf_counter()
        try:
            return func(*args)
        finally:
            self._startup_parallel_tasks[task_name] = time.perf_counter() - task_start

    def _construct_notes_sync_runtime_owner(self) -> "NotesSyncRuntimeOwner":
        """Build the application-owned lasting-sync runtime (TASK-21108).

        Named ``_construct_`` rather than the house ``_build_`` prefix on
        purpose: ``Tests/Notes/test_notes_sync_cutover.py`` fences the cutover
        keywords by matching call names that END WITH
        ``build_notes_sync_runtime_owner``, and a ``_build_...`` wrapper would
        register as a second such call and defeat the fence.

        Moved out of ``__init__`` so `Notes/notes_sync_runtime` and
        `Notes/notes_sync_legacy` leave the app import closure; the body is
        the one this app has always run, including the TASK-21112 start gate.
        Construction resolves paths through checked configuration reads;
        callers preparing a screen must keep that work off the UI loop.
        ``NotesDeviceStateStore`` only records the path here; construction
        does not open or create its database.

        Returns:
            NotesSyncRuntimeOwner: The unstarted runtime owner.
        """
        from .Notes.notes_sync_legacy import (
            legacy_sync_directory_configured,
        )
        from .Notes.notes_sync_runtime import (
            build_notes_sync_legacy_migrator,
            build_notes_sync_runtime_owner,
        )

        # TASK-21249: THE single read point for every value the owner is
        # built from. All of them are captured HERE — inside the construct,
        # under the property's lock — and flow only into the build call
        # below; nothing is re-read at start() or at use time. That is what
        # makes "moving the property's first access" (TASK-21247 gated the
        # boot read; the Library screen reads it at its own mount) unable to
        # change WHAT the owner is built with: whenever construction fires,
        # it reads the same slots, once, atomically.
        notes_sync_state_path = get_notes_sync_state_db_path()
        local_user_id = self.notes_user_id
        app_config = self.app_config
        notes_sync_watcher_interval, notes_sync_watcher_max_interval = (
            get_notes_sync_watcher_intervals(app_config)
        )
        notes_sync_migrator = build_notes_sync_legacy_migrator(
            database_path=notes_sync_state_path,
            legacy_connection=lambda: self.chachanotes_db.get_connection(),
            settings=app_config,
            note_scope_id=ScopeType.LOCAL_NOTE.value,
            file_notes_binding=self._notes_sync_file_notes_binding,
            private_paths=(notes_sync_state_path, get_chachanotes_db_path()),
        )
        return build_notes_sync_runtime_owner(
            notes_scope_service=self._notes_sync_scope_service,
            cutover_admitted=True,
            # Read live here (the restart-cutover fence pins this shape):
            # the sole-process flag is read once, at construction, under the
            # property's lock -- part of the same single read point above.
            profile_process_is_sole=self._instance_lock_status.acquired,
            database_path=notes_sync_state_path,
            migrate_legacy=notes_sync_migrator,
            file_notes_binding=self._notes_sync_file_notes_binding,
            local_user_id=local_user_id,
            recovery_capacity_bytes=get_notes_sync_recovery_capacity_bytes(app_config),
            # TASK-21112 boot gate: start only on actual configuration — the
            # legacy [notes] sync-directory key (one-time migration path) or
            # a configured root in the state DB already on disk. The
            # read-only roots probe never opens or creates the database for
            # write; a zero-profile boot therefore creates no notes-sync
            # state at all, and — TASK-21240 — neither does the EMPTY store
            # an abandoned first-time setup leaves behind re-arm this gate.
            # First-time setup (review_setup) force-starts the runtime on
            # demand. On Python 3.12 Path.exists() RAISES PermissionError
            # (pathlib no longer swallows EACCES); on a sandboxed profile
            # that deliberately rides the gate's fail-open path — one full
            # start attempt, which is the safe direction and is memoized.
            start_evidence=(
                lambda settings=app_config, state_path=notes_sync_state_path: (
                    legacy_sync_directory_configured(settings)
                    or _notes_sync_state_db_has_configured_roots(state_path)
                )
            ),
            watcher_interval_seconds=notes_sync_watcher_interval,
            watcher_max_interval_seconds=notes_sync_watcher_max_interval,
        )

    @property
    def notes_sync_runtime_owner(self) -> "NotesSyncRuntimeOwner":
        """The lasting-sync runtime owner, built lazily and cached.

        Built under a lock so a racing first access cannot produce two
        runtimes over the same state database. ``on_mount`` is the first
        reader in production.

        Returns:
            NotesSyncRuntimeOwner: The cached runtime owner.
        """
        owner = self._notes_sync_runtime_owner
        if owner is None:
            with self._notes_sync_runtime_owner_lock:
                owner = self._notes_sync_runtime_owner
                if owner is None:
                    owner = self._construct_notes_sync_runtime_owner()
                    self._notes_sync_runtime_owner = owner
        return owner

    @notes_sync_runtime_owner.setter
    def notes_sync_runtime_owner(self, owner: "NotesSyncRuntimeOwner") -> None:
        """Substitute the runtime owner (tests install doubles this way).

        Takes the same lock as the getter so the slot is coherent in both
        directions: an assignment racing a first read cannot interleave with
        the build. Non-reentrant is safe here because the build never assigns
        through this property.
        """
        with self._notes_sync_runtime_owner_lock:
            self._notes_sync_runtime_owner = owner
            # A substituted double (tests, recovery) supersedes any recorded
            # build failure -- the safe reader must not keep shadowing it.
            self.__dict__.pop("_notes_sync_runtime_build_failure", None)

    def _build_kanban_services(self) -> None:
        """Construct the Kanban trio on first access (TASK-21239, keep path).

        The owner decision recorded in that task: the Kanban interop surface
        is KEPT (retiring a filed subsystem is the owner's call, not this
        burn-down's), but its boot-time construction is deferred to first
        use exactly like the other lazy stores, because nothing in the app
        consumes it -- no screen reads these services, and the only other
        references are the Backup/Recovery participant registry (module-path
        strings) and tests. Building the trio also drags in
        `tldw_api.kanban_schemas` (76 pydantic models, TASK-21107), which is
        why the imports are function-local, not module-level: an unused
        subsystem must cost neither construction nor import at boot.

        Idempotent under the lock; the trio is built as ONE unit because
        the scope service composes the other two.
        """
        with self._kanban_services_lock:
            if self._kanban_scope_service is not None:
                return
            from tldw_chatbook.Kanban_Interop import (
                KanbanScopeService,
                LocalKanbanService,
                ServerKanbanService,
            )

            try:
                server_service = ServerKanbanService.from_config(
                    self.app_config,
                    policy_enforcer=self.service_policy_enforcer,
                )
            except ValueError:
                server_service = ServerKanbanService(
                    client=None,
                    policy_enforcer=self.service_policy_enforcer,
                )
            local_service = LocalKanbanService(
                db_path=get_user_data_dir() / "tldw_chatbook_kanban.db",
                policy_enforcer=self.service_policy_enforcer,
            )
            self._server_kanban_service = server_service
            self._local_kanban_service = local_service
            self._kanban_scope_service = KanbanScopeService(
                local_service=local_service,
                server_service=server_service,
                policy_enforcer=self.service_policy_enforcer,
            )

    @property
    def kanban_scope_service(self) -> Any:
        """The Kanban scope service, built lazily with its trio (TASK-21239)."""
        if self._kanban_scope_service is None:
            self._build_kanban_services()
        return self._kanban_scope_service

    @property
    def server_kanban_service(self) -> Any:
        """The server Kanban service, built lazily with its trio (TASK-21239)."""
        if self._server_kanban_service is None:
            self._build_kanban_services()
        return self._server_kanban_service

    @property
    def local_kanban_service(self) -> Any:
        """The local Kanban service, built lazily with its trio (TASK-21239).

        First access creates `tldw_chatbook_kanban.db` in the user data dir
        -- deliberately: only a consumer that actually touches Kanban pays
        for the store, instead of every profile getting the file at boot.
        """
        if self._local_kanban_service is None:
            self._build_kanban_services()
        return self._local_kanban_service

    def _get_library_note_import_controller(self) -> "LibraryNoteImportController":
        """Return the current app-session Notes import owner, lazily."""
        from .UI.Library_Modules.library_note_import_wiring import (
            get_library_note_import_controller,
        )

        return get_library_note_import_controller(self)

    def _read_notes_sync_runtime_owner_safe(self) -> "NotesSyncRuntimeOwner | None":
        """Read the runtime owner WITHOUT letting a build failure vanish.

        TASK-21249: the Library screen used to read this through
        ``getattr(app, "notes_sync_runtime_owner", None)`` -- which is right
        for harness doubles that lack the property, but once the name became
        a lazily-BUILDING property the getattr default also swallowed an
        exception raised INSIDE the build, painting a construction failure
        to the user as "awaiting cutover" (feature not available yet).
        This reader distinguishes the two: a real build failure is recorded
        on ``_notes_sync_runtime_build_failure`` (and logged once) so the UI
        can show a distinct, honest state; the owner slot stays None.

        Returns:
            The built (or substituted) owner, or None when the property is
            absent, unbuildable, or previously failed to build.
        """
        # Screen preparation and Notes attention may arrive together. Keep the
        # failure check and publication serialized as well as construction;
        # otherwise a waiter can retry a failed build and leave a live owner
        # shadowed by the first caller's sticky failure.
        read_lock = self.__dict__.setdefault(
            "_notes_sync_runtime_safe_read_lock", threading.Lock()
        )
        with read_lock:
            if self.__dict__.get("_notes_sync_runtime_build_failure") is not None:
                return None
            descriptor = getattr(type(self), "notes_sync_runtime_owner", None)
            if not isinstance(descriptor, property):
                return getattr(self, "notes_sync_runtime_owner", None)
            try:
                return self.notes_sync_runtime_owner
            except Exception as error:  # noqa: BLE001 - UI read must not crash
                self._notes_sync_runtime_build_failure = error
                logger.opt(exception=True).error(
                    "notes-sync runtime construction failed; the Library screen "
                    "will report a runtime error rather than feature-unavailable."
                )
                return None

    def ensure_notes_sync_runtime_started(self) -> "asyncio.Task[None] | None":
        """Schedule the owner's NON-forced ``start()`` when boot's gate skipped it.

        TASK-34000.71: on a profile with no lasting-sync root, ``on_mount``
        neither constructs nor starts the runtime (TASK-21247), and the
        Library screen later builds the owner lazily without starting it --
        so it sits at its constructor status ``"starting"``, which the setup
        gate refuses, while the one force-start that would move it
        (``review_setup``) is reachable only through the option that gate
        refuses. The Library side calls this once it holds the owner. A
        non-forced start runs the same TASK-21112 evidence probe boot would
        have: with no root it defers to ``"not_configured"`` WITHOUT opening
        the state store (the status first-time setup is offered from), and
        with a configured root it is the full start boot would have run.

        Idempotent, and a no-op in every case where there is nothing to do:
        a start task already recorded (boot's own, or an earlier call here)
        is returned as-is, so a configured user's in-flight boot start is
        never doubled or re-reported; a build failure (``safe reader``) and
        an owner double without ``start`` schedule nothing. The task slot is
        written under the owner-construction lock, so a racing first reader
        cannot schedule two starts over one owner, and it carries the boot
        path's task name and done-callback (``_observe_notes_sync_runtime_
        start``), which is what makes a lazily started runtime stop at exit
        exactly like a boot-started one. Must be called on the event-loop
        thread: without a running loop nothing is scheduled.

        Fix round 1:

        - M-1: a task THIS path scheduled is also recorded on
          ``_notes_sync_runtime_lazy_start_task``; the Library's bounded
          settle wait applies only to that one, never to boot's own.
        - M-2: a recorded task that ended with an exception or was cancelled
          (a ``RecoveryRequired`` refusal from a paused producer, say) while
          the owner still reports ``"starting"`` is the original defect in
          another coat -- setup would stay inert for the session -- so one
          call re-arms exactly one new start. Bounded: a permanently failing
          start retries once per call (one per user action), never in a
          loop, and a task that failed after the owner settled elsewhere is
          left as history.
        - M-3: ``start()`` may be a synchronous double; a non-awaitable
          result schedules nothing (the docstring's "doubles are a no-op" is
          then true in code), and an awaitable that is not a coroutine is
          awaited through a wrapper.

        Returns:
            The start task (new or existing), or None when nothing was
            scheduled.
        """
        existing = getattr(self, "_notes_sync_runtime_start_task", None)
        if existing is not None and not _task_ended_without_result(existing):
            return existing
        owner = self._read_notes_sync_runtime_owner_safe()
        start = getattr(owner, "start", None)
        if owner is None or not callable(start):
            return existing
        if existing is not None and not _owner_still_starting(owner):
            return existing
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return existing
        lock = getattr(self, "_notes_sync_runtime_owner_lock", None)
        with lock if lock is not None else contextlib.nullcontext():
            recorded = getattr(self, "_notes_sync_runtime_start_task", None)
            if recorded is not existing:
                # A racing caller already re-armed (or scheduled) under the
                # lock; one new start per call is the bound.
                return recorded
            pending = start()
            if not inspect.isawaitable(pending):
                return existing
            if not inspect.iscoroutine(pending):
                pending = _await_notes_sync_start(pending)
            task = loop.create_task(pending, name="start_notes_sync_runtime")
            task.add_done_callback(self._observe_notes_sync_runtime_start)
            self._notes_sync_runtime_start_task = task
            self._notes_sync_runtime_lazy_start_task = task
        return task

    def _build_rag_admin_services(self) -> None:
        """Construct the RAG admin service trio on first access (task-254).

        Constructor semantics are identical to the eager wiring this replaced:
        a config-driven ``ServerRAGAdminService.from_config`` with a
        ``client=None`` fallback when config resolution raises ``ValueError``,
        a ``LocalRAGAdminService`` over the media DB and local media reading
        service, and the scope service routing between them with the policy
        enforcer. Built under a lock so a racing first access from a worker
        thread cannot produce a mixed trio; idempotent once built.
        """
        with self._rag_admin_services_lock:
            if self._rag_admin_scope_service is not None:
                return
            try:
                server_service = ServerRAGAdminService.from_config(
                    self.app_config,
                    policy_enforcer=self.service_policy_enforcer,
                )
            except ValueError:
                server_service = ServerRAGAdminService(
                    client=None,
                    policy_enforcer=self.service_policy_enforcer,
                )
            local_service = LocalRAGAdminService(
                self.media_db,
                media_service=self.local_media_reading_service,
            )
            self._server_rag_admin_service = server_service
            self._local_rag_admin_service = local_service
            self._rag_admin_scope_service = RAGAdminScopeService(
                local_service=local_service,
                server_service=server_service,
                policy_enforcer=self.service_policy_enforcer,
            )

    @property
    def server_rag_admin_service(self) -> "ServerRAGAdminService":
        """Server-backed RAG admin service, built lazily and cached (task-254).

        Returns:
            ServerRAGAdminService: The cached service, constructed together
            with the local and scope services on first access.
        """
        if self._server_rag_admin_service is None:
            self._build_rag_admin_services()
        return self._server_rag_admin_service

    @property
    def local_rag_admin_service(self) -> "LocalRAGAdminService":
        """Local RAG admin service, built lazily and cached (task-254).

        Returns:
            LocalRAGAdminService: The cached service, constructed together
            with the server and scope services on first access.
        """
        if self._local_rag_admin_service is None:
            self._build_rag_admin_services()
        return self._local_rag_admin_service

    @property
    def rag_admin_scope_service(self) -> "RAGAdminScopeService":
        """Local/server RAG admin scope router, built lazily and cached (task-254).

        Returns:
            RAGAdminScopeService: The cached scope router wired to the cached
            local and server services, constructed on first access.
        """
        if self._rag_admin_scope_service is None:
            self._build_rag_admin_services()
        return self._rag_admin_scope_service

    def _persona_buddy_configured_enabled(self) -> bool:
        """Report whether ``[persona_buddy] enabled`` is set in config.

        Parses only the stdlib preference contract (``Persona_Buddy.
        preferences`` behind the now-lazy package init) -- never the
        controller chain, so a disabled profile stays PIL-free.

        Returns:
            bool: True when the persisted preferences enable the Buddy.
        """
        from .Persona_Buddy.preferences import (
            parse_persona_buddy_preferences,
        )

        config = getattr(self, "app_config", None)
        section = config.get("persona_buddy", {}) if isinstance(config, dict) else {}
        return parse_persona_buddy_preferences(section).enabled

    def _build_persona_buddy_controller(self) -> Any | None:
        """Construct and cache the app-owned Buddy controller (TASK-21103).

        Constructor semantics are identical to the eager wiring this
        replaced. Importing the controller module here is what pulls
        Persona_Visual and PIL, so it must stay out of module scope. Built
        under a lock so a racing first access from a worker thread cannot
        construct two controllers; idempotent once built.

        Returns:
            The cached controller, or None when the persona services this
            controller wires to are not present yet (early in ``__init__``,
            or on skeletal test apps) -- callers retry on next access.
        """
        with self._persona_buddy_controller_lock:
            if self._persona_buddy_controller is not None:
                return self._persona_buddy_controller
            # Independent Buddy artwork needs only the profile DB. The local
            # Persona service remains optional compatibility for legacy choices.
            local_persona_service = getattr(
                self, "local_character_persona_service", None
            )
            profile_db = getattr(self, "chachanotes_db", None)
            if local_persona_service is None and profile_db is None:
                return None
            from .Persona_Buddy.controller import (
                PersonaBuddyController,
                load_local_persona_portrait,
            )
            from .Persona_Buddy.interaction import parse_preferences
            from .Persona_Buddy.preferences import (
                parse_persona_buddy_preferences,
            )
            from .Utils.startup_logging import (
                motion_reduced,
            )  # TLDW_REDUCE_MOTION=0 wins

            self._persona_buddy_controller = PersonaBuddyController(
                preferences=parse_persona_buddy_preferences(
                    self.app_config.get("persona_buddy", {})
                ),
                local_persona_service=local_persona_service,
                portrait_loader=partial(
                    load_local_persona_portrait,
                    local_persona_service,
                ),
                profile_db=profile_db,
                profile_root=get_user_data_dir(),
                reduced_motion=lambda: bool(
                    motion_reduced(self.app_config.get("appearance", {}))
                    or not parse_preferences(
                        self.app_config.get("buddy_interaction", {})
                    ).animated
                ),
                scheduler=self.call_after_refresh,
                on_change=self._notify_persona_buddy_changed,
            )
            return self._persona_buddy_controller

    def ensure_persona_buddy_controller(self) -> Any | None:
        """Build (if needed) and return the Buddy controller for feature use.

        Explicit Buddy actions (e.g. Personas Workbench "Use for Buddy" on a
        profile whose preferences still say disabled) go through here: unlike
        the passive property, this constructs regardless of the persisted
        ``enabled`` flag so enabling from a disabled state works end to end.

        Returns:
            The controller, or None when its wiring prerequisites are absent.
        """
        return self._build_persona_buddy_controller()

    @property
    def persona_buddy_controller(self) -> Any | None:
        """App-owned Persona Buddy controller, built lazily (TASK-21103).

        Passive consumers (screen reconcile, Console sink, Workbench status)
        read this via ``getattr(app, "persona_buddy_controller", None)`` and
        already tolerate None. While unbuilt, a profile whose preferences
        leave the Buddy disabled gets None back without constructing
        anything, keeping the every-screen-mount reconcile early-out free of
        the Persona_Visual/PIL import cost. First access on an enabled
        profile -- or an explicit ``ensure_persona_buddy_controller()`` call
        from a Buddy action -- performs the one-time construction.

        Returns:
            The cached controller; None when disabled-and-unbuilt or when
            construction prerequisites are not wired yet.
        """
        controller = self._persona_buddy_controller
        if controller is not None:
            return controller
        if not self._persona_buddy_configured_enabled():
            return None
        return self._build_persona_buddy_controller()

    @persona_buddy_controller.setter
    def persona_buddy_controller(self, controller: Any | None) -> None:
        """Inject or clear the controller slot (tests and skeletal doubles).

        TASK-21236: takes the SAME lock as the builder. An unlocked write
        could interleave with a concurrent first build -- losing the
        assignment, or replacing a controller another caller already holds
        -- and that safety currently rests only on "every setter caller is
        on the UI thread", a caller property nothing enforces. The lock is
        non-reentrant-safe here because the build never assigns through
        this property.

        Args:
            controller: The controller instance to install, or None to make
                the lazy property construct anew on next enabled access.
        """
        with self._persona_buddy_controller_lock:
            self._persona_buddy_controller = controller

    def _wire_server_context_provider(self) -> None:
        self.unified_mcp_target_store = ConfiguredServerTargetStore(
            get_user_data_dir() / "mcp_server_targets.json",
        )
        self.unified_mcp_target_store.upsert_legacy_config_target(self.app_config)
        self.server_context_provider = RuntimeServerContextProvider(
            runtime_context=self.runtime_policy,
            target_store=self.unified_mcp_target_store,
            credential_store_factory=lambda: self.server_credential_store,
            app_config=self.app_config,
            credential_profile_id=default_server_credential_profile_id(),
        )

    @property
    def local_skill_trust_service(self) -> Any:
        """Local skill trust service, built on first access (TASK-21111(b))."""
        if self._local_skill_trust_service is None:
            candidate = self._build_local_skill_trust_service()
            self._local_skill_trust_service = candidate
            if _skill_wiring._skill_trust_publisher.get() is not None:
                _skill_wiring.record_native_skill_trust_candidate(self, candidate)
        return self._local_skill_trust_service

    @local_skill_trust_service.setter
    def local_skill_trust_service(self, service: Any) -> None:
        self._local_skill_trust_service = service

    @property
    def local_skills_service(self) -> Any:
        """Local skills service, built on first access (TASK-21111(b))."""
        self._build_local_skills_stack()
        return self._local_skills_service

    @local_skills_service.setter
    def local_skills_service(self, service: Any) -> None:
        self._local_skills_service = service

    @property
    def skills_scope_service(self) -> Any:
        """Skills scope facade, built on first access (TASK-21111(b))."""
        self._build_local_skills_stack()
        return self._skills_scope_service

    @skills_scope_service.setter
    def skills_scope_service(self, service: Any) -> None:
        self._skills_scope_service = service

    def _resolve_server_credential_store(self) -> None:
        """Build the OS-backed credential store, or the unavailable stand-in.

        The body ``_wire_server_context_provider`` used to run inline. It is
        deferred because ``build_default_server_credential_store()`` calls
        ``keyring.get_keyring()``, whose first invocation performs backend
        discovery (11.3 ms on macOS, including the Security.framework ctypes
        load) -- work no boot needs unless the user actually uses server
        mode. TASK-21111(b).

        Sets both ``_server_credential_store`` and
        ``_server_credential_store_unavailable_reason``; the fallback choice
        and its warning are unchanged, only their timing.
        """
        try:
            self._server_credential_store = build_default_server_credential_store()
            self._server_credential_store_unavailable_reason = None
        except CredentialStoreUnavailable as exc:
            self._server_credential_store = UnavailableServerCredentialStore(str(exc))
            self._server_credential_store_unavailable_reason = str(exc)
            logger.warning(
                "No secure OS credential store available; server tokens will "
                "remain config-only (reason={}).",
                str(exc),
            )

    @property
    def server_credential_store(self) -> Any:
        """The app's credential store, resolved on first use (TASK-21111(b))."""
        if self._server_credential_store is None:
            self._resolve_server_credential_store()
        return self._server_credential_store

    @server_credential_store.setter
    def server_credential_store(self, store: Any) -> None:
        """Inject a credential store (tests, explicit reconfiguration).

        Keeps the reason consistent with the store, so the pair can never
        disagree the way two independently-assigned attributes could.
        """
        self._server_credential_store = store
        self._server_credential_store_unavailable_reason = (
            store.message
            if isinstance(store, UnavailableServerCredentialStore)
            else None
        )

    @property
    def server_credential_store_unavailable_reason(self) -> str | None:
        """Why no OS credential store is in use, or None. Resolves on read."""
        if self._server_credential_store is None:
            self._resolve_server_credential_store()
        return self._server_credential_store_unavailable_reason

    @server_credential_store_unavailable_reason.setter
    def server_credential_store_unavailable_reason(self, reason: str | None) -> None:
        self._server_credential_store_unavailable_reason = reason

    def _publish_application_services(self) -> None:
        """Set ``self.services`` once, after composition (ADR-250 section 3)."""
        from .app_services import assemble_application_services

        self.services = assemble_application_services(self)

    def _wire_character_persona_services(self) -> None:
        from .Backup_Recovery.chat_source_participants import (
            build_persona_service,
            build_dictionary_service,
        )
        from .DB.VisualIdentity_DB import VisualIdentityRepository
        from .Persona_Visual.repository import PersonaVisualRepository

        self.server_character_persona_service = (
            ServerCharacterPersonaService.from_server_context_provider(
                self.server_context_provider,
                policy_enforcer=self.service_policy_enforcer,
            )
        )
        self.local_character_persona_service = build_persona_service(
            self.chachanotes_db
        )
        self.actor_pack_repository = ActorPackRepository(self.chachanotes_db)
        self.persona_actor_pack_coordinator = PersonaActorPackCoordinator(
            self.actor_pack_repository,
            self.local_character_persona_service,
        )
        # task-21106: crash recovery no longer runs here — synchronous SQLite
        # during __init__ cost every boot and crashed the test app factory
        # (which builds the app with chachanotes_db=None), silently disarming
        # the CSS parse-cache cliff guard. `ensure_actor_pack_recovery` now
        # runs it once per app session: kicked on a background thread from
        # `_schedule_deferred_startup_work`, and hard-gated ahead of the
        # Personas screen's first library read and (inside the coordinator)
        # every `create_persona` mutation.
        self.actor_pack_recovery_error: str | None = None
        self.actor_pack_creation_service = ActorPackCreationService(
            self.chachanotes_db,
            self.actor_pack_repository,
            self.persona_actor_pack_coordinator,
        )
        self.actor_pack_export_service = ActorPackExportService(
            self.chachanotes_db,
            self.local_character_persona_service,
            self.actor_pack_repository,
            persona_visual_repository=PersonaVisualRepository(self.chachanotes_db),
            visual_identity_repository=VisualIdentityRepository(self.chachanotes_db),
            profile_root=get_user_data_dir(),
        )
        self.actor_pack_export_controller = ActorPackExportController(
            self.actor_pack_export_service
        )
        self._actor_pack_export_shutdown_task: asyncio.Task[None] | None = None
        self.actor_pack_import_service = None
        self.actor_pack_activation_service = None
        self.actor_pack_import_controller = None
        if self.chachanotes_db is not None:
            # task-22216: this construction is pure — the staging crash
            # sweep no longer runs inside ActorPackImportService.__init__
            # (a secure_private_directory walk + scandir on every boot,
            # the task-21106 class). `ensure_actor_pack_staging_sweep`
            # runs it once per app session from the deferred startup
            # worker; the service itself gates `inspect_archive` on the
            # same once-lock, so an import racing the worker still sweeps
            # first. Guarded by
            # Tests/App/test_boot_construct_fs_side_effects.py.
            actor_pack_profile_root = get_user_data_dir()
            self.actor_pack_import_service = ActorPackImportService(
                self.actor_pack_repository,
                staging_root=actor_pack_profile_root / "actor_pack_imports",
                profile_root=actor_pack_profile_root,
                local_service=self.local_character_persona_service,
            )
            self.actor_pack_activation_service = ActorPackActivationService(
                self.chachanotes_db,
                self.local_character_persona_service,
                self.actor_pack_repository,
                self.persona_actor_pack_coordinator,
                self.actor_pack_import_service,
            )
            self.actor_pack_import_controller = ActorPackImportController(
                self.actor_pack_import_service,
                self.actor_pack_activation_service,
                refresh_callbacks=(self._refresh_after_actor_pack_import,),
            )
        self._actor_pack_import_shutdown_task: asyncio.Task[None] | None = None
        self.character_persona_scope_service = CharacterPersonaScopeService(
            local_service=self.local_character_persona_service,
            server_service=self.server_character_persona_service,
            policy_enforcer=self.service_policy_enforcer,
        )
        self.server_chat_dictionary_service = (
            ServerChatDictionaryService.from_server_context_provider(
                self.server_context_provider,
                policy_enforcer=self.service_policy_enforcer,
            )
        )
        self.local_chat_dictionary_service = build_dictionary_service(
            self.chachanotes_db
        )
        self.chat_dictionary_scope_service = ChatDictionaryScopeService(
            local_service=self.local_chat_dictionary_service,
            server_service=self.server_chat_dictionary_service,
            policy_enforcer=self.service_policy_enforcer,
        )

    def _start_actor_pack_recovery_worker(self, callback: Callable[[], Any]) -> Worker:
        # Keep this staggered callback off-loop, but retain its physical
        # outcome before App shutdown retires its database creators.
        async def recover() -> Any:
            from contextvars import Context

            from textual.worker import active_worker, get_current_worker

            from .Chat.console_preparation_reads import run_preparation_read

            gate = getattr(self, "_boot_worker_gate", None)
            if (
                self._exit
                or getattr(self, "_shutting_down", False)
                or (gate is not None and gate.is_closed)
            ):
                return None
            worker = get_current_worker()

            def invoke() -> Any:
                def call() -> Any:
                    token = active_worker.set(worker)
                    try:
                        return callback()
                    finally:
                        active_worker.reset(token)

                # Match FreshContextExecutor + Textual's old run_callable:
                # no loop ambient context, only the actual active Worker.
                return Context().run(call)

            def issued_current() -> None:
                # The boot fence applies before issue, not to completion
                # of an already issued original/custom synchronous call.
                return None

            return await run_preparation_read(
                invoke,
                creator=self,
                session_id=None,
                reads=self._actor_pack_recovery_reads,
                require_current=issued_current,
            )

        return self.run_worker(
            recover,
            name="deferred_actor_pack_recovery",
            group="actor_pack_recovery",
            exclusive=True,
            exit_on_error=False,
        )

    async def _shutdown_actor_pack_recovery(self) -> asyncio.CancelledError | None:
        """Fence queued boot work and settle exact issued native recovery."""
        self._close_boot_worker_gate("actor pack shutdown")
        reads = getattr(self, "_actor_pack_recovery_reads", None)
        if not reads:
            return None
        from .Chat.console_preparation_reads import drain_preparation_reads

        if await drain_preparation_reads(reads):
            return asyncio.CancelledError()
        return None

    def ensure_actor_pack_recovery(self) -> None:
        """Run Actor Pack crash recovery once per app session (task-21106).

        Safe to call from any thread and idempotent: the once-guard lives on
        the coordinator (screens are never cached, so a per-mount flag would
        re-run recovery on every Personas visit). Callers that may touch
        recovery-affected state before the deferred startup kick has finished
        call this first — from a worker thread, because a non-trivial recovery
        does real SQLite work.

        Preserves the exact `__init__`-era outcome mapping: a coordination
        failure records ``actor_pack_recovery_failed``; retained quarantined
        intents record ``actor_pack_recovery_blocked``. With no ChaChaNotes DB
        (the test app factory builds the app without one) recovery is skipped
        entirely, matching a boot where the profile store never opened.
        """
        coordinator = getattr(self, "persona_actor_pack_coordinator", None)
        if coordinator is None or getattr(self, "chachanotes_db", None) is None:
            return
        from .DB.base_db import operation_owned_connection

        with operation_owned_connection(self.chachanotes_db):
            first_run = not coordinator.recovery_attempted
            recovery = coordinator.ensure_recovered()
            if coordinator.recovery_error is not None:
                self.actor_pack_recovery_error = "actor_pack_recovery_failed"
                if first_run:
                    self.loguru_logger.error(
                        "Actor Pack recovery failed: actor_pack_recovery_failed"
                    )
            elif recovery is not None and recovery.blocked_intent_ids:
                self.actor_pack_recovery_error = "actor_pack_recovery_blocked"
                if first_run:
                    self.loguru_logger.warning(
                        "Actor Pack recovery retained quarantined intents: "
                        "actor_pack_recovery_blocked"
                    )

            if self.actor_pack_recovery_error is None:
                service = getattr(self, "local_character_persona_service", None)
                try:
                    from .Persona_Buddy.library import BuddyLibrary
                    from .Persona_Buddy.preferences import (
                        parse_persona_buddy_preferences,
                        persist_persona_buddy_preferences,
                        serialize_persona_buddy_preferences,
                    )

                    library = BuddyLibrary(
                        self.chachanotes_db,
                        get_user_data_dir(),
                        persona_reader=getattr(service, "get_persona_profile", None),
                    )
                    legacy_retired = False
                    if service is not None:
                        try:
                            legacy_builtin = service._find_persona_profile(
                                "local-persona-builtin-pixel-migu", include_deleted=True
                            )
                        except ValueError:
                            legacy_builtin = None
                        legacy_retired = bool(
                            legacy_builtin
                            and (
                                legacy_builtin.get("deleted")
                                or legacy_builtin.get("is_active", True) is not True
                                or library.repository.get_active_persona_pack(
                                    "local-persona-builtin-pixel-migu"
                                )
                                is None
                            )
                        )
                    library.ensure_builtin(legacy_retired=legacy_retired)
                    controller = getattr(self, "_persona_buddy_controller", None)
                    if controller is None:
                        config = getattr(self, "app_config", {})
                        previous = parse_persona_buddy_preferences(
                            config.get("persona_buddy", {})
                        )

                        def persist_unclaimed_migration(candidate):
                            # First construction reads app_config under this same lock.
                            # Keep disk admission and publication together so it sees
                            # the committed owner, or takes over migration itself.
                            with self._persona_buddy_controller_lock:
                                if (
                                    self._persona_buddy_controller is not None
                                    or parse_persona_buddy_preferences(
                                        config.get("persona_buddy", {})
                                    )
                                    != previous
                                    or not persist_persona_buddy_preferences(candidate)
                                ):
                                    return False
                                config["persona_buddy"] = (
                                    serialize_persona_buddy_preferences(candidate)
                                )
                                return True

                        library.migrate_legacy_selection(
                            previous,
                            writer=persist_unclaimed_migration,
                        )
                        controller = getattr(self, "_persona_buddy_controller", None)
                    if controller is not None:

                        def schedule_migration():
                            self.run_worker(
                                controller.migrate_legacy_selection(library),
                                group="buddy-legacy-migration",
                                exclusive=False,
                            )

                        if threading.get_ident() == getattr(self, "_thread_id", None):
                            schedule_migration()
                        else:
                            self.call_from_thread(schedule_migration)
                except Exception:  # noqa: BLE001 - a failed optional migration keeps the existing choices
                    self.loguru_logger.warning(
                        "Independent Buddy installation/migration deferred; existing choices retained"
                    )

    def ensure_actor_pack_staging_sweep(self) -> None:
        """Run the Actor Pack staging crash-sweep once per session (task-22216).

        Safe to call from any thread: the once-gate (and the lock that
        serializes it against a first ``inspect_archive``) lives on the
        import service. Called from the deferred startup worker; runs on a
        thread because the sweep does real filesystem I/O.

        A sweep failure is absorbed and logged rather than raised — the
        pre-move behavior (the sweep ran inside ``TldwCli.__init__`` via
        the service constructor, so a failure aborted app construction
        outright) is deliberately softened to match the task-21106
        recovery seam: the app stays up, the service's gate stays open,
        and the next import attempt retries the sweep and surfaces the
        same categorized error to the user.
        """
        service = getattr(self, "actor_pack_import_service", None)
        if service is None:
            return
        try:
            service.ensure_staging_swept()
        except ActorPackImportError as exc:
            # Category tokens only — the importer's errors are path-free by
            # contract, and this sink is persistent (TASK-15103 rules).
            self.loguru_logger.warning(
                "Actor Pack staging sweep failed (will retry on first "
                f"import use): {exc.category}"
            )
        except Exception as exc:  # noqa: BLE001 - isolate the startup sweep and log only the exception type
            self.loguru_logger.warning(
                "Actor Pack staging sweep failed (will retry on first "
                f"import use): {type(exc).__name__}"
            )

    def _deferred_wire_workspace_agent_provisioning(self) -> None:
        """Timer callback: run the (best-effort, non-fatal) provisioning wiring."""
        from tldw_chatbook.Workspaces.models import DEFAULT_WORKSPACE_ID

        try:
            registry = getattr(self, "workspace_registry_service", None)
            if (
                registry is not None
                and not registry.db.is_agent_backfill_complete()
                and any(
                    record.workspace_id != DEFAULT_WORKSPACE_ID
                    and not record.archived
                    and record.assistant_defaults is None
                    and not record.assistant_defaults_explicit_none
                    for record in registry.list_workspaces()
                )
            ):
                # Existing workspaces are a real first use; an empty startup
                # must not eagerly initialize the portable-profile subsystem.
                self.run_worker(
                    self.ensure_workspace_agent_provisioning(),
                    group="workspace-agent-provisioning",
                    exclusive=True,
                    exit_on_error=False,
                )
                return
            self._wire_workspace_agent_provisioning()
        except Exception as exc:  # noqa: BLE001 - defer provisioning failures to workspace setup
            self.loguru_logger.warning(  # noqa: PLE1205 - Loguru uses braces
                "Deferred workspace agent provisioning wiring failed; error_type={}",
                type(exc).__name__,
            )

    async def ensure_workspace_agent_provisioning(self) -> None:
        """Await app-owned profile authority before automatic workspace setup."""
        worker = self._deferred_wire_tool_pack_service()
        if worker is not None:
            try:
                # Modal cancellation must not cancel shared app composition.
                await asyncio.shield(worker.wait())
            except Exception as exc:  # noqa: BLE001 - convenience setup remains nonfatal
                self.loguru_logger.warning(
                    "Workspace profile initialization failed; "
                    f"error_type={type(exc).__name__}"
                )
        try:
            self._wire_workspace_agent_provisioning()
        except Exception as exc:  # noqa: BLE001 - convenience setup remains nonfatal
            self.loguru_logger.warning(
                "Workspace agent provisioning wiring failed; "
                f"error_type={type(exc).__name__}"
            )

    def _get_tool_profile_operations(self):
        """Lazily own admitted Tool Profile writes for this app session."""
        from .Tool_Packs.operations import (
            ToolProfileOperations,
            ToolProfileWriteUnavailable,
        )

        if getattr(self, "_tool_profile_operations_closed", False):
            raise ToolProfileWriteUnavailable("shutdown")
        owner = getattr(self, "_tool_profile_operations", None)
        if owner is None:
            owner = ToolProfileOperations()
            self._tool_profile_operations = owner
        return owner

    def _deferred_wire_tool_pack_service(self) -> Worker | None:
        """Schedule one complete Tool Pack composition on first feature use."""
        if (
            not getattr(self, "_ui_ready", False)
            or getattr(self, "tool_pack_service", None) is not None
        ):
            return
        if getattr(self, "_tool_pack_wiring_started", False):
            return getattr(self, "_tool_pack_composition_worker", None)
        self._tool_pack_wiring_started = True
        self.tool_pack_service_unavailable_reason = "starting"
        try:
            worker = self.run_worker(
                self._compose_tool_pack_service_off_thread,
                name="deferred_tool_pack_service_composition",
                group="tool-pack-service-composition",
                thread=True,
                exclusive=True,
                exit_on_error=False,
            )
            self._tool_pack_composition_worker = worker
            return worker
        except Exception:  # noqa: BLE001 - a worker launch failure must release the in-flight flag
            self._tool_pack_wiring_started = False
            self.tool_pack_service_unavailable_reason = "composition_unavailable"
            return None

    def _compose_tool_pack_service_off_thread(self) -> None:
        """Compose, activate, then reconcile away from the Textual event loop."""
        try:
            unified = getattr(self, "unified_mcp_service", None)
            local_control = getattr(self, "local_mcp_control_service", None)
            registry = getattr(self, "workspace_registry_service", None)
            bootstrap = getattr(self, "_tool_pack_guard_bootstrap", None)
            permission_store = getattr(unified, "permission_store", None)
            if (
                permission_store is None
                or local_control is None
                or registry is None
                or type(bootstrap) is not DeferredWorkspaceToolProfileGuard
                or getattr(registry, "tool_profile_guard", None) is not bootstrap
            ):
                self.call_from_thread(
                    self._mark_tool_pack_service_unavailable,
                    "prerequisites_unavailable",
                )
                return

            # Deferred imports are intentional: service composition pulls in
            # archive, receipt, import, activation, and removal owners.
            from tldw_chatbook.MCP.local_server_tools import (
                resolve_server_workspace_root,
            )
            from tldw_chatbook.Tool_Packs.catalog_snapshot import (
                PermissionInventoryRegistry,
            )
            from tldw_chatbook.Tool_Packs.service import ToolPackService

            inventory = PermissionInventoryRegistry.v1(
                local_control,
                fallback_root=resolve_server_workspace_root(),
            )
            service = ToolPackService.compose(
                permission_store=permission_store,
                inventory=inventory,
                workspace_registry=registry,
                receipt_root=get_user_data_dir() / "tool_pack_receipts",
            )
            attached = self.call_from_thread(
                self._attach_tool_pack_service,
                service,
                registry,
                bootstrap,
            )
            if attached is not True:
                return
            recovery = service.reconcile_receipts()
            self.call_from_thread(
                self._record_tool_pack_receipt_reconciliation,
                service,
                recovery.unavailable_category,
            )
        except Exception:  # noqa: BLE001 - thread boundary reports composition failure to the owner
            self.call_from_thread(
                self._mark_tool_pack_service_unavailable,
                "composition_unavailable",
            )

    def _attach_tool_pack_service(
        self,
        service: object,
        registry: object,
        bootstrap: object,
    ) -> bool:
        """Atomically activate one complete guard for the captured registry."""
        if getattr(self, "tool_pack_service", None) is not None:
            return False
        if (
            getattr(self, "workspace_registry_service", None) is not registry
            or getattr(self, "_tool_pack_guard_bootstrap", None) is not bootstrap
            or type(bootstrap) is not DeferredWorkspaceToolProfileGuard
            or getattr(registry, "tool_profile_guard", None) is not bootstrap
        ):
            self._mark_tool_pack_service_unavailable("prerequisites_unavailable")
            return False
        try:
            guard = service.binding_guard  # type: ignore[attr-defined]
            if bootstrap.activate(guard) is not True:
                raise RuntimeError("Tool Pack guard was already active")
            if bootstrap.active_guard is not guard:
                raise RuntimeError("Tool Pack guard activation was not atomic")
        except Exception:  # noqa: BLE001 - do not publish a partially activated guard
            self._mark_tool_pack_service_unavailable("composition_unavailable")
            return False
        self.tool_pack_service = service
        self.tool_pack_service_unavailable_reason = None
        self.tool_pack_receipt_reconciliation_unavailable_reason = "pending"
        return True

    def _record_tool_pack_receipt_reconciliation(
        self, service: object, unavailable_category: str | None
    ) -> None:
        """Record recovery only for the service that still owns authority."""
        if getattr(self, "tool_pack_service", None) is service:
            self.tool_pack_receipt_reconciliation_unavailable_reason = (
                unavailable_category
            )

    def _mark_tool_pack_service_unavailable(self, category: str) -> None:
        """Expose one stable unavailable category without diagnostic detail."""
        if getattr(self, "tool_pack_service", None) is None:
            self._tool_pack_wiring_started = False
            self.tool_pack_service_unavailable_reason = category

    def _deferred_wire_notes_sync_services(self) -> None:
        """Compose Notes organization Sync after the first interactive frame."""

        try:
            _wire_notes_sync_services(self)
        except Exception as exc:  # noqa: BLE001 - defer sync failures to Notes setup
            self.loguru_logger.warning(  # noqa: PLE1205 - Loguru uses braces
                "Deferred Notes organization Sync wiring failed; error_type={}",
                type(exc).__name__,
            )

    def _wire_workspace_agent_provisioning(self) -> None:
        """Attach the workspace agent provisioner and run the startup backfill.

        Task-8 (workspace assistant defaults): every explicit workspace gets
        a reference-backed default agent (persona + ``ws-<id>`` permission
        profile) without user wiring. The registry is constructed before
        persona services exist, so the hook is attached post-construction via
        ``set_agent_provisioner``; the backfill then covers workspaces
        created before this wiring ran. Strictly best-effort: skipped when
        the registry, local persona service, or the unified MCP service's
        permission store is unavailable, and never raises.
        """
        registry = getattr(self, "workspace_registry_service", None)
        persona_service = getattr(self, "local_character_persona_service", None)
        unified_service = getattr(self, "unified_mcp_service", None)
        permission_store = getattr(unified_service, "permission_store", None)
        if registry is not None:
            guard = registry.tool_profile_guard
            if (
                isinstance(guard, DeferredWorkspaceToolProfileGuard)
                and guard.active_guard is None
            ):
                # Do not create Persona/profile records that cannot yet be
                # bound. The create dialog or eligible startup backfill awaits
                # the existing Tool Pack composition before retrying wiring.
                return
        # Lazy import (boot budget, ADR-097): this wiring runs on a
        # post-ready timer, and importing at module scope would make
        # `Workspaces.agent_provisioning` resident at `_ui_ready`.
        from tldw_chatbook.Workspaces.agent_provisioning import (
            WorkspaceAgentProvisioner,
            run_workspace_agent_backfill,
        )

        if registry is None or persona_service is None or permission_store is None:
            logger.debug(
                "Workspace agent provisioning skipped: registry, persona "
                "service, or permission store unavailable"
            )
            return
        provisioner = WorkspaceAgentProvisioner(persona_service, permission_store)
        registry.set_agent_provisioner(provisioner.provision)
        self.workspace_agent_provisioner = provisioner
        try:
            provisioned = run_workspace_agent_backfill(
                registry=registry,
                provisioner=provisioner,
            )
        except Exception as exc:  # noqa: BLE001 - backfill cannot block workspace startup
            logger.warning(
                "Workspace agent backfill failed during app wiring; error_type={}",
                type(exc).__name__,
            )
            return
        if provisioned:
            logger.info(
                "Workspace agent backfill provisioned {} workspace(s)",
                provisioned,
            )

    def _wire_chat_conversation_services(self) -> None:
        trace_db = getattr(self, "chachanotes_db", None)
        sidecar_path = get_user_data_dir() / "tldw_chatbook_chat_rag_context.json"
        existing_service = getattr(
            self,
            "local_chat_conversation_service",
            None,
        )
        existing_migration = getattr(
            self,
            "citation_legacy_migration_service",
            None,
        )
        if (
            trace_db is not None
            and existing_service is not None
            and existing_service.db is trace_db
            and existing_service.rag_context_store_path == sidecar_path
            and existing_migration is not None
            and existing_service.citation_legacy_migration is existing_migration
        ):
            repository = getattr(
                existing_migration,
                "repository",
                getattr(self, "citation_trace_repository", None),
            )
            migration = existing_migration
            local_service = existing_service
        elif trace_db is not None:
            coordinator = getattr(
                self,
                "citation_artifact_ownership_coordinator",
                None,
            )
            coordinator_repository = (
                coordinator.trace_repository
                if coordinator is not None
                and coordinator.trace_repository.db is trace_db
                else None
            )
            local_service, repository, migration = (
                build_local_citation_conversation_service(
                    trace_db,
                    sidecar_path=sidecar_path,
                    repository=coordinator_repository,
                    defer_key=True,  # TASK-33620.8: no keyring at boot
                )
            )
        else:
            local_service = None
            repository = None
            migration = None
        if local_service is not None and migration is not None:
            from .Backup_Recovery.chat_source_participants import bind_citation_services

            bind_citation_services(local_service, migration)
        self.local_chat_conversation_service = local_service
        self.citation_trace_repository = repository
        self.citation_legacy_migration_service = migration
        self.conversation_local_marks_service = (
            ConversationLocalMarksService(trace_db) if trace_db is not None else None
        )
        runtime = getattr(self, "console_runtime", None)
        recompute_attention = getattr(
            runtime, "request_console_attention_refresh", None
        )
        if not callable(recompute_attention):
            recompute_attention = getattr(runtime, "recompute_console_attention", None)
        if callable(recompute_attention):
            recompute_attention(force_projection=True)
        self.server_chat_conversation_service = (
            ServerChatConversationService.from_server_context_provider(
                self.server_context_provider,
                policy_enforcer=self.service_policy_enforcer,
            )
        )
        self.chat_conversation_scope_service = ChatConversationScopeService(
            local_service=self.local_chat_conversation_service,
            server_service=self.server_chat_conversation_service,
            policy_enforcer=self.service_policy_enforcer,
            sync_scope_service=self.sync_scope_service,
        )
        if self.local_chat_conversation_service is not None:
            self.local_chat_conversation_service.organization_sync_service = getattr(
                self, "notes_organization_sync_service", None
            )
        self._wire_citation_artifact_ownership()

    def _wire_writing_services(self) -> None:
        try:
            self.local_writing_service = LocalWritingService(get_writing_db_path())
        except Exception:  # noqa: BLE001 - writing storage is optional at startup
            logger.opt(exception=True).warning(
                "Local writing service unavailable during app wiring"
            )
            self.local_writing_service = None
        self.server_writing_service = ServerWritingService.from_server_context_provider(
            self.server_context_provider,
            policy_enforcer=self.service_policy_enforcer,
        )
        self.writing_scope_service = WritingScopeService(
            local_service=self.local_writing_service,
            server_service=self.server_writing_service,
            policy_enforcer=self.service_policy_enforcer,
        )

    def _wire_workspace_registry_services(self) -> None:
        self.change_review_consent_service = None
        self._tool_pack_guard_bootstrap = None
        try:
            self.local_workspace_db = WorkspaceDB(
                get_workspaces_db_path(),
                CLI_APP_CLIENT_ID,
            )
            self.workspace_registry_service = LocalWorkspaceRegistryService(
                self.local_workspace_db,
            )
            self._tool_pack_guard_bootstrap = DeferredWorkspaceToolProfileGuard()
            self.workspace_registry_service.attach_tool_profile_guard(
                self._tool_pack_guard_bootstrap
            )
            self.workspace_registry_service.ensure_default_workspace()
            self.change_review_consent_service = ChangeReviewConsentService(
                self.workspace_registry_service
            )
            self.workspace_registry_service.attach_change_review_consent_service(
                self.change_review_consent_service
            )
            self.console_runtime.bind_change_review_consent_service(
                self.change_review_consent_service
            )
        except Exception:  # noqa: BLE001 - unavailable workspace storage falls back to scratch
            logger.opt(exception=True).warning(
                "Local workspace registry service unavailable during app wiring",
            )
            self.local_workspace_db = None
            self.workspace_registry_service = None
            self._tool_pack_guard_bootstrap = None

    def _wire_research_source_association(self) -> None:
        """Compose durable post-ingest association services."""

        try:
            self.research_paste_staging_store = ResearchPasteStagingStore(
                get_user_data_dir() / "research_paste_staging"
            )
        except Exception:  # noqa: BLE001 - paste staging is optional at startup
            logger.opt(exception=True).warning(
                "Private Research paste staging unavailable"
            )
            self.research_paste_staging_store = None
        try:
            from .Research_Workspace import (
                LocalResearchWorkspaceAdapter,
                ServerResearchWorkspaceAdapter,
                WorkspaceDataSource,
            )

            if self.local_workspace_db is None:
                raise RuntimeError("Workspace database is unavailable.")
            operation_store = ResearchSourceOperationStore(self.local_workspace_db)
            coordinator = ResearchSourceAssociationCoordinator(
                operation_store=operation_store,
                ingest_jobs=self.library_ingest_jobs,
                local_registry=self.workspace_registry_service,
                server_service=self.server_notes_workspace_service,
                server_context_provider=self.server_context_provider,
                catalog_requeuer=self._requeue_research_source_catalog_job,
                catalog_dispatcher=self._dispatch_research_source_catalog_job,
            )
            readiness_adapters = {}
            if self.workspace_registry_service is not None:
                readiness_adapters[WorkspaceDataSource.LOCAL] = (
                    LocalResearchWorkspaceAdapter(
                        self.workspace_registry_service,
                        media_scope_service=getattr(
                            self, "media_reading_scope_service", None
                        ),
                    )
                )
            if (
                self.server_notes_workspace_service is not None
                and self.server_context_provider is not None
            ):
                readiness_adapters[WorkspaceDataSource.SERVER] = (
                    ServerResearchWorkspaceAdapter(
                        self.server_notes_workspace_service,
                        self.server_context_provider,
                        media_scope_service=getattr(
                            self, "media_reading_scope_service", None
                        ),
                    )
                )
            readiness_coordinator = ResearchSourceReadinessCoordinator(
                operation_store=operation_store,
                adapters=readiness_adapters,
            )
            scheduler = ResearchSourceAssociationScheduler(
                coordinator=coordinator,
                operation_store=operation_store,
                readiness_coordinator=readiness_coordinator,
            )
        except Exception:  # noqa: BLE001 - research associations are optional at startup
            logger.opt(exception=True).warning(
                "Research source association unavailable during app wiring"
            )
            self.research_source_operation_store = None
            self.research_source_association_coordinator = None
            self.research_source_readiness_coordinator = None
            self.research_source_association_scheduler = None
            return
        self.research_source_operation_store = operation_store
        self.research_source_association_coordinator = coordinator
        self.research_source_readiness_coordinator = readiness_coordinator
        self.research_source_association_scheduler = scheduler

    def _build_chatbook_db_paths(self) -> dict[str, str]:
        return {
            "ChaChaNotes": str(get_chachanotes_db_path()),
            "Media": str(get_media_db_path()),
            "Prompts": str(get_prompts_db_path()),
        }

    def _wire_prompt_chatbook_services(self) -> None:
        self.local_prompt_service = LocalPromptService(prompts_interop)
        self.server_prompt_service = ServerPromptService.from_server_context_provider(
            self.server_context_provider,
            policy_enforcer=self.service_policy_enforcer,
        )

        self.local_chatbook_service = LocalChatbookService(
            self._build_chatbook_db_paths()
        )
        # ArtifactShareController is created lazily on first share use via
        # _get_artifact_share_controller(): importing its module chain at boot
        # breaches the UI-ready module census ratchet (ADR-097 — the budget
        # never rises; new imports must be deferred).
        self.server_chatbook_service = (
            ServerChatbookService.from_server_context_provider(
                self.server_context_provider,
                policy_enforcer=self.service_policy_enforcer,
            )
        )

        self.prompt_chatbook_scope_service = PromptChatbookScopeService(
            local_prompt_service=self.local_prompt_service,
            server_prompt_service=self.server_prompt_service,
            local_chatbook_service=self.local_chatbook_service,
            server_chatbook_service=self.server_chatbook_service,
            policy_enforcer=self.service_policy_enforcer,
        )
        self._wire_citation_artifact_ownership()

    def _wire_citation_artifact_ownership(self) -> None:
        """Compose cross-store citation ownership after both stores exist."""

        artifact_store = getattr(self, "local_chatbook_service", None)
        trace_db = getattr(self, "chachanotes_db", None)
        if artifact_store is None or trace_db is None:
            if not hasattr(self, "citation_artifact_ownership_coordinator"):
                self.citation_artifact_ownership_coordinator = None
            return
        repository = getattr(self, "citation_trace_repository", None)
        if repository is None or repository.db is not trace_db:
            conversation_service, repository, migration = (
                build_local_citation_conversation_service(
                    trace_db,
                    sidecar_path=get_user_data_dir()
                    / "tldw_chatbook_chat_rag_context.json",
                    defer_key=True,  # TASK-33620.8: key on first use
                )
            )
            self.local_chat_conversation_service = conversation_service
            self.citation_trace_repository = repository
            self.citation_legacy_migration_service = migration
        current = getattr(
            self,
            "citation_artifact_ownership_coordinator",
            None,
        )
        if (
            current is not None
            and current.artifact_store is artifact_store
            and current.trace_repository is repository
        ):
            return
        coordinator = CitationArtifactOwnershipCoordinator(
            artifact_store=artifact_store,
            trace_repository=repository,
        )
        artifact_store.set_citation_ownership_coordinator(coordinator)
        self.citation_artifact_ownership_coordinator = coordinator

    def _wire_evaluation_services(self) -> None:
        self.local_evaluation_service = None
        try:
            self.evaluation_orchestrator = EvaluationOrchestrator(
                client_id="tldw_cli_app"
            )
            self.local_evaluation_service = LocalEvaluationsService(
                self.evaluation_orchestrator.db
            )
        except Exception:  # noqa: BLE001 - keep startup available without the evaluation service
            logger.opt(exception=True).warning(
                "Local evaluation service unavailable during app wiring"
            )
            self.evaluation_orchestrator = None

        try:
            self.server_evaluation_service = ServerEvaluationsService.from_config(
                self.app_config,
                policy_enforcer=self.service_policy_enforcer,
            )
        except ValueError:
            self.server_evaluation_service = ServerEvaluationsService(
                client=None,
                policy_enforcer=self.service_policy_enforcer,
            )

        has_local = self.local_evaluation_service is not None
        has_server = (
            getattr(self.server_evaluation_service, "client", None) is not None
            or getattr(self.server_evaluation_service, "client_provider", None)
            is not None
        )
        if not has_local and not has_server:
            self.evaluation_scope_service = None
            return

        self.evaluation_scope_service = EvaluationScopeService(
            local_service=self.local_evaluation_service,
            server_service=self.server_evaluation_service,
            policy_enforcer=self.service_policy_enforcer,
        )

    def _wire_study_services(self) -> None:
        self.local_study_service = (
            LocalStudyService(
                self.chachanotes_db,
                notification_dispatch_service=self.notification_dispatch_service,
                notify=self.notify,
            )
            if self.chachanotes_db is not None
            else None
        )
        self.local_quiz_service = (
            LocalQuizService(
                self.chachanotes_db,
                notification_dispatch_service=self.notification_dispatch_service,
                notify=self.notify,
            )
            if self.chachanotes_db is not None
            else None
        )
        try:
            self.server_study_service = ServerStudyService.from_config(
                self.app_config,
                policy_enforcer=self.service_policy_enforcer,
            )
        except ValueError:
            self.server_study_service = ServerStudyService(
                client=None,
                policy_enforcer=self.service_policy_enforcer,
            )
        try:
            self.server_quiz_service = ServerQuizService.from_config(
                self.app_config,
                policy_enforcer=self.service_policy_enforcer,
            )
        except ValueError:
            self.server_quiz_service = ServerQuizService(
                client=None,
                policy_enforcer=self.service_policy_enforcer,
            )
        self.study_scope_service = StudyScopeService(
            local_service=self.local_study_service,
            server_service=self.server_study_service,
            policy_enforcer=self.service_policy_enforcer,
        )
        self.study_quiz_scope_service = QuizScopeService(
            local_service=self.local_quiz_service,
            server_service=self.server_quiz_service,
            policy_enforcer=self.service_policy_enforcer,
        )
        self.library_rag_search_service = LibraryLocalRagSearchService(
            notes_user_id_getter=lambda: self.notes_user_id,
            notes_scope_service_getter=lambda: self.notes_scope_service,
            media_reading_scope_service_getter=lambda: self.media_reading_scope_service,
            chachanotes_db_getter=lambda: self.chachanotes_db,
            prompt_scope_service_getter=lambda: self.prompt_scope_service,
            rag_cache_getter=self._cached_rag_service,
            rag_cache_setter=self._cache_rag_service,
        )
        self._init_library_ingest_runtime_state()
        self._wire_research_source_association()

    def _wire_research_services(self) -> None:
        """Initialize source-aware research services if the broad parity wiring has not already done so."""
        if hasattr(self, "research_scope_service") and hasattr(
            self, "research_search_scope_service"
        ):
            return

        try:
            self.local_research_service = LocalResearchService(
                get_research_db_path(),
                notification_dispatcher=self.notification_dispatch_service,
                notify=self.notify,
            )
        except Exception:  # noqa: BLE001 - keep startup available without the research service
            logger.opt(exception=True).warning(
                "Local research service unavailable during app wiring"
            )
            self.local_research_service = None
        try:
            self.server_research_service = ServerResearchService.from_config(
                self.app_config,
                policy_enforcer=self.service_policy_enforcer,
            )
        except ValueError:
            self.server_research_service = ServerResearchService(
                client=None,
                policy_enforcer=self.service_policy_enforcer,
            )
        self.research_scope_service = ResearchScopeService(
            local_service=self.local_research_service,
            server_service=self.server_research_service,
            policy_enforcer=self.service_policy_enforcer,
            sync_scope_service=getattr(self, "sync_scope_service", None),
        )
        self.local_research_search_service = LocalResearchSearchService(
            policy_enforcer=self.service_policy_enforcer,
        )
        try:
            self.server_research_search_service = (
                ServerResearchSearchService.from_config(
                    self.app_config,
                    policy_enforcer=self.service_policy_enforcer,
                )
            )
        except ValueError:
            self.server_research_search_service = ServerResearchSearchService(
                client=None,
                policy_enforcer=self.service_policy_enforcer,
            )
        self.research_search_scope_service = ResearchSearchScopeService(
            local_service=self.local_research_search_service,
            server_service=self.server_research_search_service,
            policy_enforcer=self.service_policy_enforcer,
        )

    @property
    def daily_report_demo_service(self) -> Any:
        """Build the opt-in report demo only when a demo entry point uses it."""

        service = getattr(self, "_daily_report_demo_service", None)
        if service is None:
            from .Subscriptions.daily_report_demo import DailyReportDemoService

            service = DailyReportDemoService(
                subscriptions_db=self.subscriptions_db,
                local_watchlists_getter=lambda: getattr(
                    self, "local_watchlists_service", None
                ),
                dispatch_service=self.notification_dispatch_service,
                notify=self.notify,
                tts_service_getter=lambda: getattr(self, "tts_service", None),
                tts_profile_service_getter=lambda: getattr(
                    self, "_tts_profile_service", None
                ),
            )
            self._daily_report_demo_service = service
        return service

    @daily_report_demo_service.setter
    def daily_report_demo_service(self, service: Any) -> None:
        """Preserve the public injection seam used by screens and tests."""

        self._daily_report_demo_service = service

    def _sync_v2_note_ids_present(self, note_ids: Iterable[str]) -> set[str]:
        """Which of ``note_ids`` still have a ChaChaNotes row, deleted or not.

        TASK-34000.29 (final review C-1): ``LocalFirstSyncService``'s
        ``note_exists`` seam, so a Sync v2 push never carries a purged note's
        title and text. Read at call time: ``self.chachanotes_db`` is
        assigned later in ``__init__`` than the sync services are wired. With
        no Notes database there is no purge to guard, so every id counts as
        present and nothing is held back.
        """
        notes_db = getattr(self, "chachanotes_db", None)
        if notes_db is None:
            return {str(note_id) for note_id in note_ids}
        return set(notes_db.note_ids_present(note_ids))

    def _local_automation_health(self, row: dict[str, Any]) -> tuple[str, str]:
        """Return one definition row's read-time ``(health, reason)``."""
        from .Scheduling.automation_health import compute_local_health

        return compute_local_health(self, row)

    def _cached_rag_service(self) -> Any:  # the app's RAG runtime cache (ADR-250)
        return current_app_rag_service(self)

    def _cache_rag_service(self, service: Any, generation: int) -> None:
        cache_app_rag_service(self, service, generation)

    def _wire_scheduling_service_and_loop(
        self,
        scheduled_tasks_db: Any,
        server_client: Any,
        subscriptions_db: Any,
        watchlist_projection: Any,
        briefing_projection: Any,
    ) -> None:
        """Build the scheduling service and loop (TASK-47540: moved verbatim
        out of the watchlists wiring so a refused scheduled-tasks store skips it)."""
        self.scheduling_service = SchedulingService(
            db=scheduled_tasks_db,
            server_client=server_client,
            runtime_source="local",
            watchlist_projection=watchlist_projection,
            briefing_projection=briefing_projection,
            # task-18937: reminder mutations must reach the live scheduler
            # queue on the next tick. The loop itself is constructed further
            # down, so the callback resolves it lazily -- wiring
            # `self.scheduler_loop.request_reload` directly here would freeze
            # `None`/AttributeError in before the loop exists (same getter
            # discipline as `BriefingJobHandler`'s chachanotes_db_getter).
            on_queue_changed=lambda: (
                getattr(self, "scheduler_loop", None).request_reload()
                if getattr(self, "scheduler_loop", None) is not None
                else None
            ),
            # schedules-handoff PR-2, Task 6: manual dispatch reaches health
            # and the handler through callables, without importing the handler
            # module (ADR-097) or holding the app (ADR-250). They resolve when
            # called: `self` is still mid-`__init__` here, and the handler
            # reads `self.scheduling_service`, which this statement assigns.
            active_server_id_getter=lambda: self.active_server_id,
            local_health=self._local_automation_health,
            automation_handler_getter=lambda: self._get_automation_definition_handler(),
        )

        watchlist_checks_enabled = get_cli_setting(
            "scheduling", "watchlist_checks_enabled", True
        )
        watchlist_checks_shadow = get_cli_setting(
            "scheduling", "watchlist_checks_shadow", False
        )

        watchlist_handler = None
        if watchlist_checks_enabled and subscriptions_db is not None:
            watchlist_handler = WatchlistCheckHandler(
                subscriptions_db=subscriptions_db,
                shadow_mode=watchlist_checks_shadow,
            )

        briefing_handler = None
        if briefing_projection is not None:
            briefing_handler = self._new_briefing_handler()

        # task-19561: shutdown has to be able to reach the generations this
        # handler spawns, and the scheduler loop is not a route to them --
        # they are bare `asyncio.Task`s, not workers, deliberately detached
        # from the tick. Keeping the handler itself on the app is the only
        # handle `on_unmount` has.
        self._briefing_job_handler = briefing_handler

        handlers: dict[str, Handler] = {
            "reminder": ReminderHandler(
                dispatch_service=self.notification_dispatch_service,
                notify=self.notify,
            ),
        }
        if watchlist_handler is not None:
            handlers["watchlist_job"] = watchlist_handler
        if briefing_handler is not None:
            handlers["briefing_job"] = briefing_handler

        # dreams phase 1: the Dreams cycle handler is dispatched through a
        # lazy closure (the `_dispatch_automation_definition` pattern above)
        # so its import chain stays off the `_ui_ready` module census
        # (ADR-097; the boot budget is at its limit). The projection that
        # feeds it is attached to the live queue after `_ui_ready` in
        # `_wire_dreams_scheduler_integration`, before the scheduler's
        # first queue load, so a task can only ever dispatch after both
        # exist. Cycle deps are built per dispatch via
        # `_dreams_cycle_deps` (getter-lambda discipline -- most handles do
        # not exist yet at wiring time; the getter tolerates None and the
        # handler no-ops).
        async def _dispatch_dreams_cycle(task: dict[str, Any]) -> None:
            handler = self._get_dreams_cycle_handler()
            await handler.handle(task)

        handlers["dreams_cycle"] = _dispatch_dreams_cycle

        # schedules-handoff PR-2, Task 5: local automation definitions
        # (`family="recurring_question"` in v1) are real queue rows, not
        # gated behind a config flag the way watchlist/briefing checks are
        # -- `PriorityQueue.load` only ever arms a row that is already
        # `lifecycle="configured"` with a real `next_run_at`, so there is
        # nothing here for an absent handler to leave silently unhandled.
        #
        # ADR-097 (boot-census ratchet): `AutomationDefinitionHandler`'s
        # import chain (the handler module + `schedule_compute` +
        # `slot_keys`) stays OFF the boot path -- constructed lazily on
        # the first dispatched `automation_definition` row, not here at
        # wiring time, then cached on `self` so every later dispatch
        # reuses the SAME instance. The overlap-claim guard
        # (`_claimed`/`_pending` on the handler) only works across calls
        # if it is the same object each time; building a fresh handler
        # per dispatch would silently defeat that guard.
        async def _dispatch_automation_definition(task: dict[str, Any]) -> None:
            handler = self._get_automation_definition_handler()
            await handler.handle(task)

        handlers["automation_definition"] = _dispatch_automation_definition

        self.scheduler_loop = SchedulerLoop(
            self.scheduling_service.db,
            handlers=handlers,
            poll_interval=get_cli_setting(
                "scheduling",
                "scheduler_poll_interval_seconds",
                SCHEDULER_POLL_INTERVAL_SECONDS,
            ),
            watchlist_projection=(
                watchlist_projection if watchlist_handler is not None else None
            ),
            briefing_projection=(
                briefing_projection if briefing_handler is not None else None
            ),
            # dreams phase 1: no projection here -- attaching one would
            # import it before `_ui_ready` (census ratchet).
            missed_fire_grace_seconds=get_cli_setting(
                "scheduling", "missed_fire_grace_seconds", MISSED_FIRE_GRACE_SECONDS
            ),
            handler_timeout_seconds=get_cli_setting(
                "scheduling", "handler_timeout_seconds", HANDLER_TIMEOUT_SECONDS
            ),
            # UAT finding 3a: `on_queue_changed` (above) only reloads the
            # loop's OWN in-memory queue -- it never reaches a screen.
            # This is the fallback the plan calls for: a lightweight
            # `post_message` bridge so a fired reminder's row repaints
            # without navigating away and back.
            on_reminder_dispatched=self._post_reminder_dispatched,
        )

    def _wire_watchlists_and_notifications_services(self) -> None:
        """Initialize source-aware watchlists and local notification services."""
        # task-15463: ONE SubscriptionsDB for this whole wiring. `db_factory`
        # used to be `lambda: SubscriptionsDB(...)`, and `LocalWatchlistsService.
        # _db()` called it on every service method -- so nearly every watchlists
        # read rebuilt the database object, paying a ~52-statement schema
        # `executescript` plus migration probes each time (3.4 ms against
        # 0.04 ms on a held instance; 35 ms for the first build; five-plus per
        # screen refresh). The same instance is handed to the projections, the
        # scheduled-check handler and the bundle service below, which already
        # shared one eager instance among themselves.
        #
        # Safe to share across threads: `SubscriptionsDB` connections are
        # thread-local (`DB/Subscriptions_DB.py`'s `conn` property), so each
        # `asyncio.to_thread` worker that touches this instance opens its own
        # connection to the same file. `db_factory` stays a callable because it
        # is the injectable seam tests repoint (`Tests/UI/
        # test_watchlists_inspector.py`).
        # TASK-47540: a refused store (outside the restored folders, or its
        # folder missing) degrades to "Watchlists unavailable" with the reason
        # recorded for the UI. No in-memory stand-in: it would lose what the
        # user creates. Same guard shape as `_wire_workspace_registry_services`.
        self.watchlists_storage_unavailable_reason = None
        self.schedules_storage_unavailable_reason = None
        try:
            subscriptions_db = SubscriptionsDB(
                get_subscriptions_db_path(), CLI_APP_CLIENT_ID
            )
        except Exception as exc:
            logger.opt(exception=True).warning(
                "Subscriptions database unavailable; Watchlists is off"
            )
            from .Utils.storage_unavailable import storage_refusal_reason

            self.watchlists_storage_unavailable_reason = storage_refusal_reason(exc)
            subscriptions_db = None
        # Held on the app so the FTS-backfill worker can reuse it instead of
        # constructing a second one -- see `_backfill_subscription_items_fts`,
        # where a concurrent second `_initialize_schema` was measured
        # poisoning a live connection's schema view.
        self.subscriptions_db = subscriptions_db
        # task-19561, Qodo review of PR #1972: the startup reconcile sweep runs
        # as a deferred startup task, i.e. AFTER `on_mount` has already started
        # the scheduler worker -- and the scheduler ticks immediately, so a due
        # watchlist check can have launched a real `queued`/`running` row by the
        # time the sweep looks. Unscoped, the sweep failed that live row as
        # "interrupted".
        #
        # The boundary is captured HERE, in `__init__`'s wiring, rather than
        # moved earlier in `on_mount`, precisely so that no future edit to
        # `on_mount`'s ordering can reintroduce the race: at this point there is
        # no event loop at all, so nothing in this process can yet have inserted
        # into these tables. Everything this process later creates gets a
        # strictly higher AUTOINCREMENT id and is therefore out of the sweep's
        # reach by construction. See `Subscriptions/startup_reconcile.py`.
        from tldw_chatbook.Subscriptions.startup_reconcile import (
            capture_prior_process_boundary,
        )

        self._subscriptions_prior_process_boundary = (
            capture_prior_process_boundary(subscriptions_db)
            if subscriptions_db is not None
            else None
        )
        self.local_watchlists_service = (
            LocalWatchlistsService(db_factory=lambda: subscriptions_db)
            if subscriptions_db is not None
            else None
        )
        try:
            self.server_watchlists_service = ServerWatchlistsService.from_config(
                self.app_config,
                policy_enforcer=self.service_policy_enforcer,
            )
        except ValueError:
            self.server_watchlists_service = ServerWatchlistsService(
                client=None,
                policy_enforcer=self.service_policy_enforcer,
            )
        try:
            self.server_notifications_service = (
                ServerNotificationsService.from_server_context_provider(
                    self.server_context_provider,
                    policy_enforcer=self.service_policy_enforcer,
                )
            )
        except ValueError:
            self.server_notifications_service = ServerNotificationsService(
                client=None,
                policy_enforcer=self.service_policy_enforcer,
            )
        try:
            self.client_notifications_db = ClientNotificationsDB(
                get_notifications_db_path(),
                CLI_APP_CLIENT_ID,
            )
        except Exception as exc:
            logger.opt(exception=True).error(
                "Failed to initialize client notifications DB; using in-memory store: {}",
                exc,
            )
            self.client_notifications_db = ClientNotificationsDB(
                ":memory:",
                CLI_APP_CLIENT_ID,
            )
        self._wire_server_parity_state_repositories()
        self.client_notifications_service = ClientNotificationsService(
            store=self.client_notifications_db,
            policy_enforcer=self.service_policy_enforcer,
        )
        self.notification_dispatch_service = NotificationDispatchService(
            store=self.client_notifications_db,
            policy_enforcer=self.service_policy_enforcer,
        )
        server_client = SchedulingServerClient(self.server_notifications_service)

        # `subscriptions_db` is the single instance built at the top of this
        # method (task-15463); it used to be constructed here, separately from
        # the service's own per-call construction.
        watchlist_projection = (
            WatchlistProjection(subscriptions_db)
            if subscriptions_db is not None
            else None
        )

        # `briefing_projection` is built here, BEFORE `SchedulingService`, so
        # it can be passed straight into the constructor (task-1810) rather
        # than after -- `SchedulingService.list_tasks` needs it live from the
        # moment the service exists, unlike `briefing_handler` below (built
        # later; only `SchedulerLoop`, constructed further down this method,
        # consumes it). Constructing it earlier changes nothing about its
        # behavior: it only depends on `subscriptions_db`, already created
        # above.
        briefing_schedules_enabled = coerce_bool_setting(
            get_cli_setting("scheduling", "briefing_schedules_enabled", True)
        )
        briefing_projection = (
            BriefingProjection(subscriptions_db)
            if briefing_schedules_enabled and subscriptions_db is not None
            else None
        )

        try:
            scheduled_tasks_db = ScheduledTasksDB(get_scheduled_tasks_db_path())
        except Exception as exc:
            logger.opt(exception=True).warning(
                "Scheduled-tasks database unavailable; Schedules is off"
            )
            from .Utils.storage_unavailable import storage_refusal_reason

            self.schedules_storage_unavailable_reason = storage_refusal_reason(exc)
            scheduled_tasks_db = None
        self.scheduling_service = None
        self.scheduler_loop = None
        if scheduled_tasks_db is not None:
            self._wire_scheduling_service_and_loop(
                scheduled_tasks_db,
                server_client,
                subscriptions_db,
                watchlist_projection,
                briefing_projection,
            )
        # The report demo is opt-in. Keep its audio stack off first paint and
        # let the property above build it on the first demo entry-point read.
        self._daily_report_demo_service = None
        self.notifications_scope_service = NotificationsScopeService(
            local_service=self.client_notifications_service,
            server_service=self.server_notifications_service,
            policy_enforcer=self.service_policy_enforcer,
            event_state_repository=self.event_state_repository,
            server_event_scope_provider=self._server_notification_event_scope,
        )
        self.home_active_work_adapter = LocalNotificationHomeActiveWorkAdapter(
            notification_service=self.client_notifications_service,
            watchlist_service=self.local_watchlists_service,
            chatbook_service=self.local_chatbook_service,
            server_event_service=self.notifications_scope_service,
            runtime_policy=self.runtime_policy,
            flashcards_due_provider=self._local_flashcards_due_count,
            # self.library_ingest_jobs is a plain in-memory registry (no DB,
            # no I/O) assigned later in __init__ (_wire_study_services); this
            # lambda closes over self so it resolves lazily on first Home
            # compose rather than at wiring time here.
            ingest_jobs_provider=lambda: self.library_ingest_jobs.jobs(),
            # Open-task queue feeds (spec §4); same lazy-self closure reason
            # as ingest_jobs_provider -- local_evaluation_service and
            # media_db are assigned later in __init__.
            eval_open_runs_provider=lambda: self._local_eval_open_run_counts(),
            read_later_count_provider=lambda: self._local_read_later_count(),
        )
        try:
            self.server_claims_service = ServerClaimsService.from_config(
                self.app_config,
                policy_enforcer=self.service_policy_enforcer,
            )
        except ValueError:
            self.server_claims_service = ServerClaimsService(
                client=None,
                policy_enforcer=self.service_policy_enforcer,
            )
        self.claims_scope_service = ClaimsScopeService(
            server_service=self.server_claims_service,
            policy_enforcer=self.service_policy_enforcer,
        )

        try:
            self.server_meetings_service = ServerMeetingsService.from_config(
                self.app_config,
                policy_enforcer=self.service_policy_enforcer,
            )
        except ValueError:
            self.server_meetings_service = ServerMeetingsService(
                client=None,
                policy_enforcer=self.service_policy_enforcer,
            )
        self.meetings_scope_service = MeetingsScopeService(
            server_service=self.server_meetings_service,
            policy_enforcer=self.service_policy_enforcer,
        )
        self.server_prompt_studio_service = (
            ServerPromptStudioService.from_server_context_provider(
                self.server_context_provider,
                policy_enforcer=self.service_policy_enforcer,
            )
        )
        self.prompt_studio_scope_service = PromptStudioScopeService(
            server_service=self.server_prompt_studio_service,
            policy_enforcer=self.service_policy_enforcer,
        )
        # TASK-21239: the Kanban trio used to be constructed here, at boot,
        # paying the module import chain (76 pydantic models in
        # `tldw_api.kanban_schemas`, TASK-21107) and creating
        # `tldw_chatbook_kanban.db` in the user data dir for a subsystem
        # with zero in-app consumers. It is now a lazy property trio -- see
        # `kanban_scope_service` -- so an unused subsystem costs nothing at
        # boot and no Kanban DB file is created until first access.
        try:
            self.server_translation_service = ServerTranslationService.from_config(
                self.app_config,
                policy_enforcer=self.service_policy_enforcer,
            )
        except ValueError:
            self.server_translation_service = ServerTranslationService(
                client=None,
                policy_enforcer=self.service_policy_enforcer,
            )
        self.translation_scope_service = TranslationScopeService(
            server_service=self.server_translation_service,
            policy_enforcer=self.service_policy_enforcer,
        )
        try:
            self.server_voice_assistant_service = (
                ServerVoiceAssistantService.from_config(
                    self.app_config,
                    policy_enforcer=self.service_policy_enforcer,
                )
            )
        except ValueError:
            self.server_voice_assistant_service = ServerVoiceAssistantService(
                client=None,
                policy_enforcer=self.service_policy_enforcer,
            )
        self.voice_assistant_scope_service = VoiceAssistantScopeService(
            server_service=self.server_voice_assistant_service,
            policy_enforcer=self.service_policy_enforcer,
        )
        try:
            self.server_companion_service = ServerCompanionService.from_config(
                self.app_config,
                policy_enforcer=self.service_policy_enforcer,
            )
        except ValueError:
            self.server_companion_service = ServerCompanionService(
                client=None,
                policy_enforcer=self.service_policy_enforcer,
            )
        self.companion_scope_service = CompanionScopeService(
            server_service=self.server_companion_service,
            policy_enforcer=self.service_policy_enforcer,
        )
        try:
            self.server_personalization_service = (
                ServerPersonalizationService.from_config(
                    self.app_config,
                    policy_enforcer=self.service_policy_enforcer,
                )
            )
        except ValueError:
            self.server_personalization_service = ServerPersonalizationService(
                client=None,
                policy_enforcer=self.service_policy_enforcer,
            )
        self.personalization_scope_service = PersonalizationScopeService(
            server_service=self.server_personalization_service,
            policy_enforcer=self.service_policy_enforcer,
        )
        try:
            self.server_outputs_service = ServerOutputsService.from_config(
                self.app_config,
                policy_enforcer=self.service_policy_enforcer,
            )
        except ValueError:
            self.server_outputs_service = ServerOutputsService(
                client=None,
                policy_enforcer=self.service_policy_enforcer,
            )
        self.outputs_scope_service = OutputsScopeService(
            local_service=None,
            server_service=self.server_outputs_service,
            policy_enforcer=self.service_policy_enforcer,
        )
        # Research services: ONE wiring path, not two. This used to duplicate
        # `_wire_research_services` verbatim here (task-16332); the method's
        # own already-wired guard makes calling it from this earlier-in-
        # `__init__` bootstrap equivalent to the old embedded copy, and the
        # later direct `_wire_research_services()` call then early-returns.
        self._wire_research_services()
        self.local_chat_grammars_service = LocalChatGrammarsService(
            store_path=get_user_data_dir() / "tldw_chatbook_chat_grammars.json",
            policy_enforcer=self.service_policy_enforcer,
        )
        try:
            self.server_chat_grammars_service = ServerChatGrammarsService.from_config(
                self.app_config,
                policy_enforcer=self.service_policy_enforcer,
            )
        except ValueError:
            self.server_chat_grammars_service = ServerChatGrammarsService(
                client=None,
                policy_enforcer=self.service_policy_enforcer,
            )
        self.chat_grammars_scope_service = ChatGrammarsScopeService(
            local_service=self.local_chat_grammars_service,
            server_service=self.server_chat_grammars_service,
            policy_enforcer=self.service_policy_enforcer,
        )
        self.local_feedback_service = LocalFeedbackService(
            store_path=get_user_data_dir() / "tldw_chatbook_feedback.json",
            policy_enforcer=self.service_policy_enforcer,
        )
        try:
            self.server_feedback_service = ServerFeedbackService.from_config(
                self.app_config,
                policy_enforcer=self.service_policy_enforcer,
            )
        except ValueError:
            self.server_feedback_service = ServerFeedbackService(
                client=None,
                policy_enforcer=self.service_policy_enforcer,
            )
        self.feedback_scope_service = FeedbackScopeService(
            local_service=self.local_feedback_service,
            server_service=self.server_feedback_service,
            policy_enforcer=self.service_policy_enforcer,
        )
        _collections_wiring._wire_collections_inputs(self)
        try:
            self.server_connectors_service = ServerConnectorsService.from_config(
                self.app_config,
                policy_enforcer=self.service_policy_enforcer,
            )
        except ValueError:
            self.server_connectors_service = ServerConnectorsService(
                client=None,
                policy_enforcer=self.service_policy_enforcer,
            )
        self.connectors_scope_service = ConnectorsScopeService(
            server_service=self.server_connectors_service,
            policy_enforcer=self.service_policy_enforcer,
        )
        _skill_wiring._wire_skill_inputs(self)
        try:
            self.server_tools_service = ServerToolsService.from_config(
                self.app_config,
                policy_enforcer=self.service_policy_enforcer,
            )
        except ValueError:
            self.server_tools_service = ServerToolsService(
                client=None,
                policy_enforcer=self.service_policy_enforcer,
            )
        self.tools_scope_service = ToolsScopeService(
            server_service=self.server_tools_service,
            policy_enforcer=self.service_policy_enforcer,
        )
        try:
            self.server_mcp_governance_service = ServerMCPGovernanceService.from_config(
                self.app_config,
                policy_enforcer=self.service_policy_enforcer,
            )
        except ValueError:
            self.server_mcp_governance_service = ServerMCPGovernanceService(
                client=None,
                policy_enforcer=self.service_policy_enforcer,
            )
        self.mcp_governance_scope_service = MCPGovernanceScopeService(
            server_service=self.server_mcp_governance_service,
            policy_enforcer=self.service_policy_enforcer,
        )
        self.local_mcp_store = LocalMCPStore(
            get_user_data_dir() / "local_mcp_store.json",
        )
        self.local_mcp_control_service = LocalMCPControlService(
            store=self.local_mcp_store,
            policy_enforcer=self.service_policy_enforcer,
            # The bundle is published after wiring; before then: unavailable.
            storage_provider=lambda: getattr(
                getattr(self, "services", None), "storage", None
            ),
        )
        self.unified_mcp_context_store = UnifiedMCPContextStore(
            get_user_data_dir() / "unified_mcp_context.json",
        )

        def _build_unified_mcp_client_for_target(target: Any) -> "MCPUnifiedClient":
            # Deferred import: avoid module-scope tldw_api schema import (task-285 phase 2).
            from tldw_chatbook.tldw_api import MCPUnifiedClient

            if getattr(target, "auth_reference", None) == "legacy:tldw_api":
                root_client = build_runtime_api_client(
                    app_config=self.app_config,
                    endpoint_url=target.base_url,
                    auth_method=target.auth_mode,
                )
            else:
                root_client = build_runtime_api_client(
                    endpoint_url=target.base_url,
                    auth_token=target.auth_reference,
                    auth_method=target.auth_mode,
                )
            return MCPUnifiedClient(root_client)

        self.server_unified_mcp_service = ServerUnifiedMCPService(
            client_factory=_build_unified_mcp_client_for_target,
            policy_enforcer=self.service_policy_enforcer,
            target_store=self.unified_mcp_target_store,
        )
        self.unified_mcp_service = UnifiedMCPControlPlaneService(
            target_store=self.unified_mcp_target_store,
            context_store=self.unified_mcp_context_store,
            local_service=self.local_mcp_control_service,
            server_service=self.server_unified_mcp_service,
        )
        try:
            self.server_text2sql_service = ServerText2SQLService.from_config(
                self.app_config,
                policy_enforcer=self.service_policy_enforcer,
            )
        except ValueError:
            self.server_text2sql_service = ServerText2SQLService(
                client=None,
                policy_enforcer=self.service_policy_enforcer,
            )
        self.text2sql_scope_service = Text2SQLScopeService(
            server_service=self.server_text2sql_service,
            policy_enforcer=self.service_policy_enforcer,
        )
        self.server_sync_service = ServerSyncService.from_server_context_provider(
            self.server_context_provider,
            policy_enforcer=self.service_policy_enforcer,
            state_repository=self.sync_state_repository,
        )
        self.sync_scope_service = SyncScopeService(
            server_service=self.server_sync_service,
            policy_enforcer=self.service_policy_enforcer,
            state_repository=self.sync_state_repository,
        )
        self.sync_v2_dataset_keys: dict[str, bytes] = {}
        self.notes_organization_repository = None
        self.local_first_sync_service = LocalFirstSyncService(
            server_service=self.server_sync_service,
            state_repository=self.sync_state_repository,
            local_store=getattr(self, "sync_v2_local_store", None),
            dataset_keys=self.sync_v2_dataset_keys,
            notes_organization_repository=self.notes_organization_repository,
            personal_context_runtime_loader=(self._load_personal_context_sync_runtime),
            # Final review C-1: the purge guard at the only place content
            # leaves the device, from the ChaChaNotes database.
            note_exists=self._sync_v2_note_ids_present,
        )
        self.sync_restore_service = SyncRestoreService(
            server_service=self.server_sync_service,
            local_store=getattr(self, "sync_v2_local_store", None),
            dataset_keys=self.sync_v2_dataset_keys,
            notes_organization_repository=self.notes_organization_repository,
        )
        self.manual_sync_control_service = ManualSyncControlService(
            state_repository=self.sync_state_repository,
            local_first_sync_service=self.local_first_sync_service,
            dataset_keys=self.sync_v2_dataset_keys,
        )
        for domain_scope_service in (
            getattr(self, "chat_conversation_scope_service", None),
            getattr(self, "media_reading_scope_service", None),
            getattr(self, "notes_scope_service", None),
            getattr(self, "research_scope_service", None),
        ):
            if domain_scope_service is not None:
                domain_scope_service.sync_scope_service = self.sync_scope_service
        self.server_runtime_service = ServerRuntimeService.from_server_context_provider(
            self.server_context_provider,
            policy_enforcer=self.service_policy_enforcer,
        )
        self.server_runtime_scope_service = ServerRuntimeScopeService(
            server_service=self.server_runtime_service,
            policy_enforcer=self.service_policy_enforcer,
        )
        self.active_server_capability_service = ActiveServerCapabilityService(
            runtime_context=self.runtime_policy,
            server_runtime_scope_service=self.server_runtime_scope_service,
            target_store=self.unified_mcp_target_store,
        )
        self.local_llm_provider_catalog_service = LocalLLMProviderCatalogService(
            provider_catalog_loader=lambda: dict(
                getattr(self, "providers_models", {}) or {}
            ),
            local_provider_names=set(LOCAL_PROVIDERS),
            default_provider=get_cli_setting("chat_defaults", "provider", None),
            policy_enforcer=self.service_policy_enforcer,
        )
        # ADR-020: load the disk-backed model catalog cache before selectors build.
        self.model_catalog_disk_store = self._init_model_catalog_disk_store()
        try:
            self.server_llm_provider_catalog_service = (
                ServerLLMProviderCatalogService.from_config(
                    self.app_config,
                    policy_enforcer=self.service_policy_enforcer,
                )
            )
        except ValueError:
            self.server_llm_provider_catalog_service = ServerLLMProviderCatalogService(
                client=None,
                policy_enforcer=self.service_policy_enforcer,
            )
        self.llm_provider_catalog_scope_service = LLMProviderCatalogScopeService(
            local_service=self.local_llm_provider_catalog_service,
            server_service=self.server_llm_provider_catalog_service,
            policy_enforcer=self.service_policy_enforcer,
        )
        self.local_audio_services_service = LocalAudioServicesService(
            tts_provider_loader=lambda: {
                "chatbook_tts": {"available": True, "source": "local"}
            },
            stt_provider_loader=lambda: {
                "chatbook_stt": {"available": True, "source": "local"}
            },
            voice_catalog_loader=lambda: {},
            history_store_path=get_user_data_dir() / "tldw_chatbook_audio_history.json",
            policy_enforcer=self.service_policy_enforcer,
        )
        try:
            self.server_audio_services_service = ServerAudioServicesService.from_config(
                self.app_config,
                policy_enforcer=self.service_policy_enforcer,
            )
        except ValueError:
            self.server_audio_services_service = ServerAudioServicesService(
                client=None,
                policy_enforcer=self.service_policy_enforcer,
            )
        self.audio_services_scope_service = AudioServicesScopeService(
            local_service=self.local_audio_services_service,
            server_service=self.server_audio_services_service,
            policy_enforcer=self.service_policy_enforcer,
        )
        self.server_auth_account_service = (
            ServerAuthAccountService.from_server_context_provider(
                self.server_context_provider,
                policy_enforcer=self.service_policy_enforcer,
            )
        )
        self.auth_account_scope_service = AuthAccountScopeService(
            server_service=self.server_auth_account_service,
            policy_enforcer=self.service_policy_enforcer,
            server_context_provider=self.server_context_provider,
        )
        try:
            self.server_user_governance_service = (
                ServerUserGovernanceService.from_config(
                    self.app_config,
                    policy_enforcer=self.service_policy_enforcer,
                )
            )
        except ValueError:
            self.server_user_governance_service = ServerUserGovernanceService(
                client=None,
                policy_enforcer=self.service_policy_enforcer,
            )
        self.user_governance_scope_service = UserGovernanceScopeService(
            server_service=self.server_user_governance_service,
            policy_enforcer=self.service_policy_enforcer,
        )
        try:
            self.server_sharing_service = ServerSharingService.from_config(
                self.app_config,
                policy_enforcer=self.service_policy_enforcer,
            )
        except ValueError:
            self.server_sharing_service = ServerSharingService(
                client=None,
                policy_enforcer=self.service_policy_enforcer,
            )
        self.sharing_scope_service = SharingScopeService(
            server_service=self.server_sharing_service,
            policy_enforcer=self.service_policy_enforcer,
        )
        try:
            self.server_web_clipper_service = ServerWebClipperService.from_config(
                self.app_config,
                policy_enforcer=self.service_policy_enforcer,
            )
        except ValueError:
            self.server_web_clipper_service = ServerWebClipperService(
                client=None,
                policy_enforcer=self.service_policy_enforcer,
            )
        self.web_clipper_scope_service = WebClipperScopeService(
            server_service=self.server_web_clipper_service,
            policy_enforcer=self.service_policy_enforcer,
        )
        try:
            self.server_web_scraping_service = ServerWebScrapingService.from_config(
                self.app_config,
                policy_enforcer=self.service_policy_enforcer,
            )
        except ValueError:
            self.server_web_scraping_service = ServerWebScrapingService(
                client=None,
                policy_enforcer=self.service_policy_enforcer,
            )
        self.web_scraping_scope_service = WebScrapingScopeService(
            server_service=self.server_web_scraping_service,
            policy_enforcer=self.service_policy_enforcer,
        )
        self.watchlist_scope_service = WatchlistScopeService(
            local_service=self.local_watchlists_service,
            server_service=self.server_watchlists_service,
            policy_enforcer=self.service_policy_enforcer,
        )
        self.watchlist_bundle_service = (
            WatchlistBundleService(subscriptions_db)
            if subscriptions_db is not None
            else None
        )
        for service in (self.local_media_reading_service, self.local_watchlists_service):
            if service is None:
                continue  # TASK-47540: refused subscriptions store
            service.notification_dispatcher = self.notification_dispatch_service
            service.notify = self.notify

    def _get_dreams_cycle_handler(self) -> Any:  # dreams phase 1
        """Lazily construct and memoize the Dreams cycle handler.

        ADR-097 (boot-census ratchet): the handler module's import chain
        stays off the boot path -- built on first dispatch, then cached on
        `self` (the `_get_automation_definition_handler` pattern). Shutdown
        reachability does not depend on which instance runs a cycle:
        spawned cycles are held in the handler module's own set, which
        `on_unmount` reaches directly.
        """
        handler = getattr(self, "_dreams_cycle_handler", None)
        if handler is None:
            from .Scheduling.scheduler.handlers.dreams_handler import (
                DreamsCycleHandler,
            )

            handler = DreamsCycleHandler(deps_getter=lambda: self._dreams_cycle_deps())
            self._dreams_cycle_handler = handler
        return handler

    def get_dreams_db(self) -> Any:  # dreams phase 1
        """The Dreams DB, created on first use while Dreams is enabled.

        Returns ``None`` while ``[dreams] enabled`` is off (an off-by-default
        feature must not create storage) or when the database cannot open.
        Called from the UI thread and from the scheduler's queue-load
        worker thread, hence the lock around first construction.
        """
        from .Dreams.settings import dreams_setting

        from .Backup_Recovery.activation import execution_allowed

        if not execution_allowed(("db.dreams",), get_dreams_db_path()):
            return None
        if not dreams_setting("enabled"):
            return getattr(self, "dreams_db", None)
        with self._dreams_db_lock:
            if getattr(self, "dreams_db", None) is None:
                try:
                    from .DB.Dreams_DB import DreamsDB

                    self.dreams_db = DreamsDB(get_dreams_db_path(), CLI_APP_CLIENT_ID)
                except Exception:  # noqa: BLE001 - Dreams storage is an optional owner
                    logger.opt(exception=True).warning(
                        "Dreams DB unavailable",
                    )
                    return None
            return self.dreams_db

    def get_guardian_db(self) -> Any:  # guardian task 1
        """The Guardian DB, created on first use while Guardian is enabled.

        Returns ``None`` while ``[guardian] enabled`` is off (ADR-204
        contract 1: an off-by-default feature must not create storage) or
        when the database cannot open. Reachable from the UI thread and
        from the checker's ``asyncio.to_thread`` record hops, hence the
        lock around first construction. Every Guardian import is deferred
        to this call site (ADR-097 boot-census ratchet); NOTHING calls
        this builder until the Task 3 settings toggle flips the feature
        on, so importing or mounting the app with Guardian off never
        creates the file.
        """
        from .Guardian.settings import guardian_db_path, guardian_setting

        if not guardian_setting("enabled"):
            return None
        from .Backup_Recovery.activation import execution_allowed

        selected_path = guardian_db_path()
        if not execution_allowed(("db.guardian",), selected_path):
            return None
        with self._guardian_db_lock:
            if getattr(self, "guardian_db", None) is None:
                try:
                    from .DB.Guardian_DB import GuardianDB

                    self.guardian_db = GuardianDB(selected_path, CLI_APP_CLIENT_ID)
                except Exception:  # noqa: BLE001 - optional owner construction fails closed
                    logger.opt(exception=True).warning(
                        "Guardian DB unavailable",
                    )
                    return None
            return self.guardian_db

    def _dreams_cycle_deps(self):  # dreams phase 1
        """Build ``CycleDeps`` for a scheduled or catch-up Dreams cycle.

        Returns ``None`` when Dreams cannot run right now (disabled, or no
        Dreams database) so every caller -- the scheduled handler's
        ``deps_getter`` and the boot catch-up -- skips cleanly instead of
        constructing a cycle over missing handles. Every collaborator is a
        GETTER LAMBDA resolved at cycle time, never an instance captured
        here: this method is first reachable from the handler wiring inside
        ``__init__`` (same construction-order trap the
        ``chachanotes_db_getter`` comment block documents), and most of the
        handles below do not exist yet at wiring time. The imports are
        deferred to first real use (ADR-097 boot-census ratchet): the
        cycle-service chain loads only when a cycle actually runs.
        """
        from .Dreams.cycle_service import CycleDeps
        from .Dreams.settings import dreams_setting
        from .Dreams.story_service import resolve_dreams_chat

        if not dreams_setting("enabled"):
            return None
        dreams_db = self.get_dreams_db()
        if dreams_db is None:
            return None
        return CycleDeps(
            dreams_db=dreams_db,
            chachanotes_db_getter=lambda: getattr(self, "chachanotes_db", None),
            media_db_getter=lambda: getattr(self, "media_db", None),
            subs_db_getter=lambda: getattr(self, "subscriptions_db", None),
            # Raw attribute read, not `get_personal_context_service()`:
            # that method BOOTSTRAPS the service (imports the Personal
            # Context stack on first call) and the discovery cycle only
            # carries this handle for the profile-refresh flows -- a
            # missing service must stay a cheap None.
            pc_service_getter=lambda: getattr(self, "_personal_context_service", None),
            # May raise RuntimeError when no provider resolves; run_cycle
            # catches that and degrades the cycle by design.
            chat_getter=resolve_dreams_chat,
            # Dreams phase 2 (Qodo #1/#13, PR #2890): the track lifecycle
            # sweep disables a retired wrapper's dream-created subscription
            # and linked reminder through these seams. Same getter-lambda
            # discipline as the rest of the bag -- resolved at sweep time,
            # None degrades to the legacy sweep behavior, never an error.
            subs_service_getter=lambda: getattr(self, "local_watchlists_service", None),
            scheduling_db_getter=lambda: getattr(
                getattr(self, "scheduling_service", None), "db", None
            ),
            # guardian: the aggregate Dreams feed (ADR-204 contract 3) --
            # resolved at cycle time so the enabled-gated builder returns
            # None while Guardian is off, and the profile refresh skips
            # the source silently.
            guardian_db_getter=lambda: self.get_guardian_db(),
        )

    def _start_dreams_boot_catchup(self) -> None:  # dreams phase 1
        """Run the Dreams boot catch-up worker when enabled and due.

        Guarded so a disabled Dreams never constructs deps -- or even
        imports the cycle chain (ADR-097). A COROUTINE worker, non-
        exclusive: the catch-up cycle runs alongside the scheduler rather
        than contending with its worker group.
        """
        from .Dreams.settings import dreams_setting

        if not (dreams_setting("enabled") and dreams_setting("catchup_enabled")):
            return
        deps = self._dreams_cycle_deps()
        if deps is None:
            return
        from .Dreams.cycle_service import run_catchup_if_due

        self.run_worker(
            run_catchup_if_due(deps),
            exclusive=False,
            group="dreams",
        )

    def storage_unavailable_text(self, feature: str) -> str | None:
        """Why Watchlists or Schedules is off, or None when its store opened."""
        from .Utils.storage_unavailable import storage_unavailable_copy

        if feature == "Watchlists":
            reason = getattr(self, "watchlists_storage_unavailable_reason", None)
            key, getter = "subscriptions_db_path", get_subscriptions_db_path
        else:
            reason = getattr(self, "schedules_storage_unavailable_reason", None)
            key, getter = "scheduled_tasks_db_path", get_scheduled_tasks_db_path
        if not reason:
            return None
        try:
            path = getter()
        except Exception:
            path = None
        return storage_unavailable_copy(feature, key, reason, path)

    def storage_unavailable_note(self) -> str:
        """Leading-space copy for each refused store, or "" when none is."""
        texts = [self.storage_unavailable_text(f) for f in ("Schedules", "Watchlists")]
        return "".join(" " + t for t in texts if t)

    def _announce_refused_storage(self) -> None:
        """TASK-47540: once the UI is ready, tell the user what is off and why."""
        for feature in ("Watchlists", "Schedules"):
            text = self.storage_unavailable_text(feature)
            if text:
                self.notify(text, severity="warning", markup=False, timeout=30)

    def _wire_dreams_scheduler_integration(self) -> None:  # dreams phase 1
        """Wire Dreams into the live scheduler after `_ui_ready`.

        Every Dreams import -- the DB, the projection, the cycle chain --
        stays off the first-paint module census by landing here, AFTER the
        census's synchronous `_ui_ready` snapshot is taken but in the same
        slice as the scheduler worker start, so the worker's first queue
        load already sees the projection (the worker coroutine cannot run
        before this slice yields). The queue attribute is the same post-hoc
        seam the briefing settings refresh already uses
        (`self.scheduler_loop.queue.briefing_projection = ...`); the
        projection is built unconditionally because its `[dreams] enabled`
        gate and cadence are read live on every `tasks()` call. The Dreams
        DB itself is NOT built here: `get_dreams_db` creates it on first
        use while `[dreams] enabled` is set, so a default (disabled)
        install never creates `dreams.sqlite`.
        """
        if self.scheduler_loop is None:
            return  # TASK-47540: scheduled-tasks store refused
        from .Scheduling.services.dreams_projection import DreamsProjection

        self.scheduler_loop.queue.dreams_projection = DreamsProjection(
            self.get_dreams_db
        )
        self._start_dreams_boot_catchup()
        from .Dreams.track_reconcile import first_dispatch_gate, reconcile_at_boot

        gate = first_dispatch_gate(self.scheduler_loop)  # before either runs
        self.run_worker(reconcile_at_boot(self, gate), exclusive=False, group="dreams")

        # dreams phase 2: the track-check handler rides the same post-
        # `_ui_ready` seam (ADR-097 boot-census ratchet: deferred import
        # only, nothing Dreams-shaped at module scope). It reuses the SAME
        # cycle deps getter with the notification dispatcher attached via
        # `CycleDeps.dispatch_getter`, so a `changed` track verdict can
        # reach the shared inbox; a missing dispatcher degrades to a run
        # row without delivery inside `run_track_check`, never an error.
        # The loop's handler dict is mutated in place, in the same slice
        # as the projection attach above -- the scheduler worker cannot
        # run before this slice yields, so a `dream_track_check` task can
        # only ever dispatch after its handler exists.
        from .Scheduling.scheduler.handlers.dream_track_handler import (
            DreamTrackHandler,
        )

        def _dreams_track_deps():
            deps = self._dreams_cycle_deps()
            if deps is not None:
                deps.dispatch_getter = lambda: self.notification_dispatch_service
            return deps

        self.scheduler_loop.handlers["dream_track_check"] = DreamTrackHandler(
            deps_getter=_dreams_track_deps
        )

    def _wire_guardian_scheduler_integration(self) -> None:  # guardian task 2
        """Wire the Guardian daily trend task into the live scheduler.

        Same post-``_ui_ready`` seam as the Dreams wiring above (ADR-097
        boot-census ratchet: deferred imports only, nothing
        Guardian-shaped at module scope; this method is imported-lazy at
        its call site in ``_on_ui_ready``'s tail). The projection is built
        unconditionally because its ``[guardian] enabled`` gate is read
        live on every ``tasks()`` call; the Guardian store itself is built
        lazily by the enabled-gated ``get_guardian_db`` builder, so a
        default (disabled) install never creates ``guardian.sqlite``. The
        handler's deps getter re-reads the gate and the store on every
        dispatch, so a mid-session disable stops the daily runs without a
        restart.
        """
        if self.scheduler_loop is None:
            return  # TASK-47540: scheduled-tasks store refused
        from .Scheduling.services.guardian_projection import GuardianProjection

        self.scheduler_loop.queue.guardian_projection = GuardianProjection(
            self.get_guardian_db
        )

        from .Guardian.settings import guardian_setting
        from .Scheduling.scheduler.handlers.guardian_trend_handler import (
            GuardianTrendDeps,
            GuardianTrendHandler,
        )

        def _guardian_trend_deps():
            if not guardian_setting("enabled"):
                return None
            db = self.get_guardian_db()
            if db is None:
                return None
            return GuardianTrendDeps(
                guardian_db=db,
                dispatch_service=self.notification_dispatch_service,
            )

        self.scheduler_loop.handlers["guardian_trends"] = GuardianTrendHandler(
            deps_getter=_guardian_trend_deps
        )

    def _observe_notes_sync_runtime_start(self, task: asyncio.Task[None]) -> None:
        """Consume a detached startup failure without exposing private detail."""

        if task.cancelled():
            return
        if task.exception() is not None:
            logger.error("Notes sync runtime startup failed.")
            return
        try:
            screen = self.screen
        except ScreenStackError:
            # TASK-34000.71: the Library side can schedule a start on an app
            # that is not running (a harness mounts the screen over an
            # un-run app instance); a done-callback must not raise.
            return
        refresh = getattr(screen, "refresh_notes_sync_runtime", None)
        if callable(refresh):
            self.call_after_refresh(refresh)

    def _wire_watchlists_command_service(self) -> None:
        """Share one Console/UI Watchlists command facade over app owners."""
        from tldw_chatbook.Subscriptions.briefing_service import (
            resolve_persisted_briefing_defaults,
        )
        from tldw_chatbook.Tools.watchlists_command_service import (
            WatchlistsCommandService,
        )
        from tldw_chatbook.runtime_policy.bootstrap import (
            load_default_runtime_source_state,
        )

        scheduler = self.scheduler_loop
        coordinator = self.watchlists_operation_coordinator
        if coordinator is None:
            # TASK-47540: the subscriptions store was refused.
            self.watchlists_command_service = None
            return
        self.watchlists_command_service = WatchlistsCommandService(
            runtime_source_loader=load_default_runtime_source_state,
            create_sources_batch=self.local_watchlists_service.create_sources_exact_batch_sync,
            create_collection=self.watchlist_bundle_service.create_with_sources,
            update_collection_sources=self.watchlist_bundle_service.update_sources,
            accept_source_checks=coordinator.submit_checks,
            accept_briefing=coordinator.submit_briefing,
            resolve_collection_sources=self.watchlist_bundle_service.list_sources,
            set_briefing_schedule=self.subscriptions_db.set_watchlist_briefing_settings,
            get_briefing_schedule=self.subscriptions_db.get_briefing_schedule,
            briefing_schedules_enabled=lambda: coerce_bool_setting(
                get_cli_setting("scheduling", "briefing_schedules_enabled", True)
            ),
            # TASK-47540: no scheduler (its store was refused) is a clean
            # "not running" state; a cadence request then says why it fails.
            scheduler_running=lambda: scheduler is not None and bool(scheduler.running),
            request_scheduler_reload=scheduler.request_reload if scheduler else None,
            wait_scheduler_reload=lambda token, timeout: (
                scheduler.wait_for_reload_blocking(token, timeout=timeout)
            ),
            schedules_unavailable=lambda: self.storage_unavailable_text("Schedules"),
            default_briefing_defaults=resolve_persisted_briefing_defaults,
        )

    def _new_briefing_handler(self) -> BriefingJobHandler:
        """Resolve late-bound services on both startup and live re-enable."""
        subscriptions_db = self.subscriptions_db

        def refresh_briefing_history(watchlist_id: int) -> None:
            # Also refresh a mounted reader underneath a modal.
            for screen in self.screen_stack:
                refresh = getattr(screen, "refresh_scheduled_briefing", None)
                if callable(refresh):
                    refresh(subscriptions_db, watchlist_id)

        return BriefingJobHandler(
            admission_open=lambda: self.scheduler_loop.briefing_admission_open(),
            request_reload=lambda: self.scheduler_loop.request_reload(),
            on_history_changed=refresh_briefing_history,
            subscriptions_db=subscriptions_db,
            chachanotes_db_getter=lambda: getattr(self, "chachanotes_db", None),
            dispatch_service=self.notification_dispatch_service,
            notify=self.notify,
            # TASK-26027: group repeat brief failures into one incident
            # (the ScheduledTasks DB owns the durable state machine).
            incident_recorder=getattr(self.scheduling_service, "db", None),
        )

    def apply_briefing_schedules_enabled(self, enabled: bool) -> Any:
        """Apply the persisted global briefing gate to existing runtime owners.

        Raises:
            TypeError: ``enabled`` is not a bool.
            StorageUnavailableError: Schedules or Watchlists was refused at start;
                the message is the user-facing copy.
        """
        if type(enabled) is not bool:
            raise TypeError("enabled must be a bool")
        if self.scheduler_loop is None or self.subscriptions_db is None:
            # TASK-47540: a refused store has no briefings to gate; say why.
            from .Utils.storage_unavailable import StorageUnavailableError

            raise StorageUnavailableError(
                self.storage_unavailable_note().strip() or "Schedules is unavailable."
            )
        if enabled and self._briefing_job_handler is None:
            self._briefing_job_handler = self._new_briefing_handler()
            self.scheduler_loop.handlers["briefing_job"] = self._briefing_job_handler
        projection = BriefingProjection(self.subscriptions_db) if enabled else None
        self.scheduling_service.briefing_projection = projection
        self.scheduler_loop.queue.briefing_projection = projection
        return self.scheduler_loop.request_reload()

    def _wire_llamacpp_snapshot_service(self) -> None:
        """Reserve lazy owner slots without importing the snapshot stack at boot."""
        self._llamacpp_snapshot_service = None
        self._llamacpp_snapshot_setup_task = None

    @property
    def llamacpp_snapshot_service(self) -> Any:
        """Compose snapshots on first Models/launch use (ADR-097, ADR-119)."""
        owner = self._llamacpp_snapshot_service
        if owner is None:
            from tldw_chatbook.Event_Handlers.LLM_Management_Events.server_lifecycle import (
                snapshot_claim_is_live,
            )
            from tldw_chatbook.LLM_Management.snapshot_service import (
                LlamaCppSnapshotService,
            )

            owner = LlamaCppSnapshotService(
                None, lambda claim: snapshot_claim_is_live(self, claim)
            )
            self._llamacpp_snapshot_service = owner
        if self.is_running and self._llamacpp_snapshot_setup_task is None:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                # Pre-run callers and launch workers can inspect the owner safely.
                pass
            else:
                self._llamacpp_snapshot_setup_task = loop.create_task(
                    owner.initialize(
                        lambda: get_user_data_dir() / "llamacpp_snapshots"
                    ),
                    name="initialize_llamacpp_snapshots",
                )
        return owner

    @llamacpp_snapshot_service.setter
    def llamacpp_snapshot_service(self, service: Any) -> None:
        """Preserve the public injection seam used by screens and tests."""
        self._llamacpp_snapshot_service = service


from typing import NamedTuple  # noqa: F401, I001 - original definition-time importing slot


import sys as _defining_sys

_skill_wiring._install_skill_source(_defining_sys.modules[__name__])
_collections_wiring._install_collections_source(_defining_sys.modules[__name__])
