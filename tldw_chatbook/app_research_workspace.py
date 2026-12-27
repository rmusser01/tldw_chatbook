"""Compose the Research Workspace's Local and Server authority adapters."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any
from weakref import WeakKeyDictionary

from .Research_Workspace import (
    LocalResearchWorkspaceAdapter,
    ResearchPresentationOverlayStore,
    ResearchWorkspaceController,
    ServerResearchWorkspaceAdapter,
    WorkspaceDataSource,
)

from .app_services import (
    read_chat_database,
    read_console_runtime,
    read_server_context_provider,
    read_workspace_registry,
)

if TYPE_CHECKING:
    from .app import TldwCli
    from .Research_Workspace.contracts import QualifiedWorkspaceRef
    from .Research_Workspace.local_chat import LocalResearchChat
    from .UI.Screens.research_workspace_screen import ResearchWorkspaceScreen
    from .Workspaces.registry_service import LocalWorkspaceRegistryService


@dataclass(slots=True)
class _StudioOperations:
    """Studio and Chat work that Retry can continue, kept while screens come and go."""

    local: dict = field(default_factory=dict)
    server: dict = field(default_factory=dict)
    speech_jobs: dict = field(default_factory=dict)
    chat_answers: dict = field(default_factory=dict)
    names: dict = field(default_factory=dict)


# Each visit to Research builds a new screen and new adapters.
_STUDIO_OPERATIONS: WeakKeyDictionary[Any, _StudioOperations] = WeakKeyDictionary()


def has_unsaved_chat_answer(app: TldwCli) -> bool:
    """Whether a finished Local Chat answer still waits for Retry to save it."""
    operations = _STUDIO_OPERATIONS.get(app)
    return operations is not None and bool(operations.chat_answers)


def _unsaved_results(app: TldwCli) -> list[tuple[QualifiedWorkspaceRef, Any]]:
    """Return the workspace and output kind of each result; a Chat answer has none."""
    kept = _STUDIO_OPERATIONS.get(app)
    if kept is None:
        return []
    return [
        *((answer.request.workspace, None) for answer in kept.chat_answers.values()),
        *(
            (attempt.request.workspace, attempt.request.output_kind)
            for attempts in (kept.local, kept.server)
            for attempt in attempts.values()
            if attempt.unsaved_result
        ),
    ]


def has_unsaved_research_result(app: TldwCli) -> bool:
    """Whether quitting would lose a finished Research answer or output."""
    return bool(_unsaved_results(app))


async def confirm_research_quit(app: TldwCli) -> bool:
    """Ask before quitting loses a finished Research result, whatever tab is open."""
    results = _unsaved_results(app)
    if not results:
        return True
    from .UI.Research_Workspace_Modules.studio_output_card import output_label
    from .Widgets.confirmation_dialog import ConfirmationDialog, await_quit_prompt

    ref, kind = results[0]
    owner = ref.data_source.value.title()
    name = " ".join(_STUDIO_OPERATIONS[app].names.get(ref, "").split())[:60]
    place = f'"{name}" ({owner})' if name else f"a {owner} workspace"
    what = f"The {output_label(kind) if kind else 'Chat answer'} in {place}"
    if others := len(results) - 1:
        what += f" and {others} other result{'s' if others > 1 else ''} are"
        them, where = "them", "each workspace"
    else:
        what += " is"
        them, where = "it", "that workspace"
    dialog = ConfirmationDialog(
        title="Quit without saving the Research result?",
        # The dialog shows this text without markup, so a name needs no escaping.
        message=f"{what} not saved yet. Quitting loses {them}. "
        f"To keep {them}, stay, open {where} in Research and retry.",
        confirm_label="Quit without saving",
        cancel_label="Stay",
    )
    return bool(await await_quit_prompt(app, dialog, no_answer=False))


def _optional_service[T](read: Callable[[], T]) -> T | None:
    """Read a typed app attribute that may be unavailable during startup."""
    try:
        return read()
    except AttributeError:
        return None


def _configured_base_url(app: TldwCli, provider: str) -> str | None:
    """Return the llama.cpp address Console would use; other providers need none."""
    from .Chat.console_chat_controller import resolve_console_selection_core
    from .Chat.console_runtime import _provider_config_for_app
    from .Chat.console_session_settings import ConsoleSessionSettings

    return resolve_console_selection_core(
        ConsoleSessionSettings(provider=provider),
        app_config=_provider_config_for_app(app),
    ).base_url


def _local_chat(
    app: TldwCli,
    registry: LocalWorkspaceRegistryService,
    overlay: ResearchPresentationOverlayStore,
    unsaved: dict,
) -> LocalResearchChat | None:
    conversations = _optional_service(lambda: app.local_chat_conversation_service)
    database = read_chat_database(app)
    runtime = read_console_runtime(app)
    if conversations is None or database is None or runtime is None:
        return None
    from .Chat.chat_persistence_service import ChatPersistenceService
    from .Research_Workspace.local_chat import LocalResearchChat, search_local

    return LocalResearchChat(
        ChatPersistenceService(
            database,
            workspace_registry=registry,
            citation_repository=_optional_service(
                lambda: app.citation_trace_repository
            ),
        ),
        conversations,
        runtime.ensure_provider_gateway,
        partial(search_local, app),
        overlay,
        unsaved,
        partial(_configured_base_url, app),
    )


def create_research_workspace_screen(
    app: TldwCli, screen_class: type[ResearchWorkspaceScreen], user_data_dir: Path
) -> ResearchWorkspaceScreen:
    """Construct a fresh Research screen with the currently active services."""
    ports = {}
    studio_operations = _STUDIO_OPERATIONS.setdefault(app, _StudioOperations())
    local_service = read_workspace_registry(app)
    media_scope_service = _optional_service(lambda: app.media_reading_scope_service)
    operation_store = _optional_service(lambda: app.research_source_operation_store)
    association_scheduler = _optional_service(lambda: app.research_source_association_scheduler)
    chatbook_service = _optional_service(lambda: app.local_chatbook_service)
    policy_enforcer = _optional_service(lambda: app.service_policy_enforcer)
    overlay_store = ResearchPresentationOverlayStore(
        user_data_dir / "research_workspace_overlay.json"
    )
    if local_service is not None:
        from .Research_Workspace.local_studio import LocalStudioAdapter

        chat = _local_chat(
            app, local_service, overlay_store, studio_operations.chat_answers
        )
        ports[WorkspaceDataSource.LOCAL] = LocalResearchWorkspaceAdapter(
            local_service,
            media_scope_service=media_scope_service,
            operation_store=operation_store,
            association_scheduler=association_scheduler,
            notes_scope_service=_optional_service(lambda: app.notes_scope_service),
            notes_user_id=_optional_service(lambda: app.notes_user_id) or "",
            chat=chat,
            studio=LocalStudioAdapter(
                local_service,
                chatbook_service,
                _optional_service(lambda: app.local_study_service),
                _optional_service(lambda: app.local_quiz_service),
                audio=_optional_service(lambda: app.audio_services_scope_service),
            )
            if chat
            else None,
            studio_attempts=studio_operations.local,
        )
    server_service = _optional_service(lambda: app.server_notes_workspace_service)
    server_context_provider = read_server_context_provider(app)
    if server_service is not None and server_context_provider is not None:
        ports[WorkspaceDataSource.SERVER] = ServerResearchWorkspaceAdapter(
            server_service,
            server_context_provider,
            media_scope_service=media_scope_service,
            operation_store=operation_store,
            association_scheduler=association_scheduler,
            chat_overlay=overlay_store,
            chat_policy_enforcer=policy_enforcer,
            studio_attempts=studio_operations.server,
            speech_jobs=studio_operations.speech_jobs,
        )
    copy_workspace = None
    if WorkspaceDataSource.LOCAL in ports and WorkspaceDataSource.SERVER in ports:
        from .Research_Workspace.copy_workspace import ResearchWorkspaceCopy

        copy_workspace = ResearchWorkspaceCopy(
            ports[WorkspaceDataSource.LOCAL],
            ports[WorkspaceDataSource.SERVER],
            local_service,
            chatbook_service,
            policy_enforcer=policy_enforcer,
        )
    return screen_class(
        app,
        controller=ResearchWorkspaceController(ports, names=studio_operations.names),
        overlay_store=overlay_store,
        operation_store=operation_store,
        association_scheduler=association_scheduler,
        paste_staging_store=_optional_service(lambda: app.research_paste_staging_store),
        copy_workspace=copy_workspace,
    )
