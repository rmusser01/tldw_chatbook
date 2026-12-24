"""Reversible settlement of the app's installed live-capture producers."""

import asyncio
import inspect
import logging
import sys
import time
from dataclasses import dataclass
from ..app_services import installed_article_listening

from .bootstrap import RecoveryRequired
from .local_content_lifetime import participant as content_lifetime
from .rag_definition_participant import participant as definition_participant
from .rag_definition_participant import retained_issues
from .rag_projection_lifetime import participant as projection_lifetime


@dataclass(frozen=True)
class _Hook:
    owner: object
    close: object
    drain: object
    resume: object


def _bind(owner, module, name, prefix="_maintenance"):
    """Bind original methods of an existing installed owner, without creating it."""
    if owner is None:
        return None
    loaded = sys.modules.get("tldw_chatbook." + module)
    expected = None if loaded is None else vars(loaded).get(name)
    if expected is None or type(owner) is not expected:
        raise RecoveryRequired("runtime_owner_unqualified")
    try:
        return _Hook(
            owner,
            getattr(expected, prefix + "_close_admission"),
            getattr(expected, prefix + "_drain"),
            getattr(expected, prefix + "_resume"),
        )
    except AttributeError:
        raise RecoveryRequired("runtime_owner_maintenance_unavailable") from None


async def _settle_stage(hooks, closed, deadline):
    """Fence a dependency level together, then wait for accepted work to finish."""
    for hook in hooks:
        if hook is None or hook in closed:
            continue
        # Retain before invoking: a failing close may already have fenced intake.
        closed.append(hook)
        hook.close(hook.owner)
    for hook in hooks:
        if hook is not None and not await hook.drain(hook.owner, deadline):
            raise RecoveryRequired("runtime_work_not_settled")


def _readmit_native_holds(holds):
    """Wait on actual ordinary gates without nesting native admission contexts."""
    for hold in holds:
        # Existing source leases remain owned during each native wait.
        with hold.authority.normal(hold.names):
            pass


async def _wait_for_native_readmission():
    """Retain refused producers until their existing native gates reopen."""
    from . import storage_admission as storage

    with storage._lock:
        holds = tuple(set(storage._holds.values()) | storage._retiring_holds)
    # Ordinary admission validates the actual gate and pending state. A
    # deferred pause probe cannot establish that a refused request ended.
    completion = asyncio.create_task(asyncio.to_thread(_readmit_native_holds, holds))
    cancellation = None
    while not completion.done():
        try:
            await asyncio.shield(completion)
        except asyncio.CancelledError as error:
            cancellation = cancellation or error
    completion.result()
    if cancellation is not None:
        raise cancellation


async def _resume_hooks(closed):
    """Resume in dependency order, preserving failed owners for explicit recovery."""
    cancellation = None
    while closed:
        hook = closed[-1]
        result = hook.resume(hook.owner)
        if inspect.isawaitable(result):
            completion = asyncio.ensure_future(result)
            while not completion.done():
                try:
                    await asyncio.shield(completion)
                except asyncio.CancelledError as error:
                    cancellation = cancellation or error
            completion.result()
        closed.pop()
    if cancellation is not None:
        raise cancellation


def _app_hook(app, prefix):
    return _bind(app, "app", "TldwCli", prefix)


#: Probe reasons that mean the user can save or discard something; both
#: spellings are in use (unsaved_editors, rag_definition_participant).
_SAVE_DISCARD_REASONS = frozenset({"needs-user-save-discard", "needs_user_save_discard"})


def _unsaved_and_unchecked(issues):
    """Split probe issues into unsaved and not-checked labels (TASK-43700).

    Only a save-or-discard reason is unsaved work. Any other reason (an owner
    whose state is unknown, an unqualified RAG source) may hold nothing to
    save, so it is named as not checked instead.
    """
    unsaved, unchecked = {}, {}
    for issue in issues:
        label = getattr(issue, "label", None)
        if isinstance(label, str):
            reason = getattr(issue, "reason", None)
            (unsaved if reason in _SAVE_DISCARD_REASONS else unchecked)[label] = None
    return list(unsaved), [label for label in unchecked if label not in unsaved]


def unsaved_work_detail(issues) -> str:
    """Name what kept the app from pausing (TASK-43700); labels are app-owned."""
    unsaved, unchecked = _unsaved_and_unchecked(issues)
    parts = []
    if unsaved:
        parts.append("Unsaved work: " + ", ".join(unsaved) + ".")
    if unchecked:
        parts.append("Could not check for unsaved work in: " + ", ".join(unchecked) + ".")
    return " ".join(parts)


def recovery_restart_notice(issues) -> str:
    """The recovery-restart pre-check's warning (TASK-43700).

    It asks the user to save or discard only when unsaved work was found;
    with only unchecked owners it asks them to check.
    """
    unsaved, unchecked = _unsaved_and_unchecked(issues)
    action = "Check for" if unchecked and not unsaved else "Save or discard"
    return f"{action} unsaved work before continuing in recovery mode. {unsaved_work_detail(issues)}".strip()


def _unsaved_refusal(issues):
    from .pause_refusals import refused_pause

    return refused_pause("needs_user_save_discard", unsaved_work_detail(issues) or None)


def _console_hooks(app, screens):
    from .unsaved_editors import _exact

    runtime = app.console_runtime
    if runtime is not None and not _exact(
        runtime, "Chat.console_runtime", "ConsoleRuntime"
    ):
        raise RecoveryRequired("runtime_owner_unqualified")
    controller = None if runtime is None else runtime.chat_controller
    producers = [
        _bind(runtime, "Chat.console_runtime", "ConsoleRuntime", "_canvas_maintenance"),
        _bind(
            controller,
            "Chat.console_chat_controller",
            "ConsoleChatController",
            "maintenance",
        ),
        _bind(
            app.console_image_edit_operations,
            "Chat.console_image_edit_operations",
            "ImageEditOperationRegistry",
        ),
    ]
    views = []
    for screen in screens:
        if not _exact(screen, "UI.Screens.chat_screen", "ChatScreen"):
            continue
        producers.append(
            _bind(
                screen._dictation,
                "UI.Console_Modules.dictation",
                "ConsoleDictationController",
                "maintenance",
            )
        )
        producers.append(
            _bind(
                screen._video,
                "UI.Console_Modules.video",
                "ConsoleVideoController",
            )
        )
        views.extend(
            (
                _bind(
                    screen,
                    "UI.Screens.chat_screen",
                    "ChatScreen",
                    "_console_sync_maintenance",
                ),
                _bind(
                    screen._image,
                    "UI.Console_Modules.image",
                    "ConsoleImageController",
                    "_recovered_images",
                ),
            )
        )
    return producers, views


def _authoring_owners(screens):
    """Enumerate existing authoring screens and controls without mounting any."""
    declarations = (
        ("UI.Screens.chat_screen", "ChatScreen"),
        ("UI.Screens.library_screen", "LibraryScreen"),
        ("UI.Screens.settings_screen", "SettingsScreen"),
        ("UI.Screens.personas_screen", "PersonasScreen"),
        ("UI.Screens.stts_screen", "STTSScreen"),
        ("UI.STTS_Window", "STTSWindow"),
        ("UI.stts_profile_library", "TTSProfileEditorModal"),
        ("Widgets.Library.library_notes_canvas", "LibraryNotesCanvas"),
        ("Widgets.Library.library_file_notes_workspace", "LibraryFileNotesWorkspace"),
        ("Widgets.Library.library_prompts_canvas", "LibraryPromptsListCanvas"),
        ("UI.Evals.bench_editor", "BenchEditor"),
        ("UI.Evals.character_bench_editor", "CharacterBenchEditor"),
    )
    owners = {}
    for module, name in declarations:
        loaded = sys.modules.get("tldw_chatbook." + module)
        expected = None if loaded is None else vars(loaded).get(name)
        if expected is None:
            continue
        for screen in screens:
            if isinstance(screen, expected):
                owners[id(screen)] = screen
            for child in screen.query(expected):
                owners[id(child)] = child
    return tuple(owners.values())


class RuntimeMaintenance:
    """Own one app settlement attempt on its event-loop task.

    Producer settlement alone is not native capture authority. The storage gate
    still checks actual outstanding native resources and installed coverage.
    """

    def __init__(self, app):
        _app_hook(app, "_speech_initialization")
        self.app = app
        self.task = asyncio.current_task()
        self.closed = []
        self.screens = ()
        self.logging_handlers = []
        self.pause = None
        self._settled = False

    def _check(self):
        if self.task is not asyncio.current_task():
            raise RecoveryRequired("runtime_maintenance_wrong_task")

    def _owner_snapshot(self):
        from ..Subscriptions import article_listening_lease

        app = self.app
        runtime = app.console_runtime
        service = app.tts_service
        # These concrete callers must drain before exactly the installed child
        # they invoke. An injected alternate child is not covered by this order.
        for caller_name, child_name, installed_name in (
            (
                "manual_sync_control_service",
                "local_first_sync_service",
                "local_first_sync_service",
            ),
            ("local_first_sync_service", "server_service", "server_sync_service"),
            ("sync_scope_service", "server_service", "server_sync_service"),
            ("unified_mcp_service", "local_service", "local_mcp_control_service"),
            ("unified_mcp_service", "server_service", "server_unified_mcp_service"),
            ("writing_scope_service", "local_service", "local_writing_service"),
            ("research_scope_service", "local_service", "local_research_service"),
        ):
            caller = getattr(app, caller_name, None)
            if caller is not None and getattr(caller, child_name, None) is not getattr(
                app, installed_name, None
            ):
                raise RecoveryRequired("runtime_owner_unqualified")
        return tuple(
            id(owner)
            for owner in (
                runtime,
                None if runtime is None else runtime.chat_controller,
                app.console_image_edit_operations,
                installed_article_listening(app),
                article_listening_lease.listening_producer,
                app.scheduler_loop,
                getattr(app, "db_status_manager", None),
                app.evaluation_orchestrator,
                app.local_audio_services_service,
                app.file_notes_session_owner,
                getattr(app, "_notes_sync_runtime_owner", None),
                getattr(app, "writing_scope_service", None),
                getattr(app, "research_scope_service", None),
                getattr(app, "manual_sync_control_service", None),
                getattr(app, "local_first_sync_service", None),
                getattr(app, "sync_scope_service", None),
                getattr(app, "server_sync_service", None),
                getattr(app, "local_mcp_control_service", None),
                getattr(app, "unified_mcp_service", None),
                getattr(app, "server_unified_mcp_service", None),
                app._tts_handler,
                app._stts_handler,
                app._tts_voice_bundle_service,
                app._tts_profile_service,
                app._tts_profile_repository,
                app._local_stt_dispatch_coordinator,
                app.audio_cpp_model_install_owner,
                app._audio_cpp_artifact_lease_coordinator,
                service,
                service.registry,
                service._clone_materializer,
            )
        )

    def unsaved_editors(self):
        """Read both mounted editors and memory retained across navigation."""
        from .unsaved_editors import probe_unsaved_editors

        self._check()
        return retained_issues(self.app) + probe_unsaved_editors(
            console_runtime=self.app.console_runtime,
            editors=_authoring_owners(tuple(self.app.screen_stack)),
            screen_state_store=self.app.screen_state_store,
        )

    async def settle_producers(self, deadline):
        """Settle upstream work before closing the services it still needs."""
        from ..Subscriptions import article_listening_lease

        self._check()
        if self.closed or self._settled:
            raise RecoveryRequired("runtime_maintenance_already_started")
        app = self.app
        await _settle_stage(
            [_app_hook(app, "_screen_navigation")], self.closed, deadline
        )
        await _settle_stage(
            [
                _bind(
                    definition_participant,
                    "Backup_Recovery.rag_definition_participant",
                    "DefinitionParticipant",
                )
            ],
            self.closed,
            deadline,
        )
        if unsaved := self.unsaved_editors():
            raise _unsaved_refusal(unsaved)
        # Fence delivery before producers settle: accepted completions may
        # publish autoplay while draining. Resume it after service/handler gates.
        delivery = _app_hook(app, "_speech_delivery")
        self.closed.append(delivery)
        delivery.close(delivery.owner)
        await _settle_stage(
            [_app_hook(app, "_speech_initialization")], self.closed, deadline
        )
        self._owners = self._owner_snapshot()
        await _settle_stage(
            [
                _bind(
                    installed_article_listening(app),
                    "Subscriptions.article_listening_service",
                    "ArticleListeningService",
                )
            ],
            self.closed,
            deadline,
        )
        listening = _bind(
            article_listening_lease.listening_producer,
            "Subscriptions.article_listening_lease",
            "ListeningProducer",
        )
        await _settle_stage([listening], self.closed, deadline)
        self.screens = tuple(app.screen_stack)
        producers, views = _console_hooks(app, self.screens)
        producers.extend(
            (
                _app_hook(app, "_ingest_maintenance"),
                _bind(
                    getattr(app, "db_status_manager", None),
                    "Utils.db_status_manager",
                    "DBStatusManager",
                ),
                _bind(app.scheduler_loop, "Scheduling.scheduler.loop", "SchedulerLoop"),
                _bind(
                    app.evaluation_orchestrator,
                    "Evals.eval_orchestrator",
                    "EvaluationOrchestrator",
                ),
                _bind(
                    app.local_audio_services_service,
                    "Audio_Services_Interop.local_audio_services_service",
                    "LocalAudioServicesService",
                ),
                _bind(
                    app.file_notes_session_owner,
                    "Notes.file_notes_session_owner",
                    "FileNotesSessionOwner",
                ),
                _bind(
                    getattr(app, "_notes_sync_runtime_owner", None),
                    "Notes.notes_sync_runtime",
                    "NotesSyncRuntimeOwner",
                ),
                _bind(
                    getattr(app, "writing_scope_service", None),
                    "Writing_Interop.writing_scope_service",
                    "WritingScopeService",
                ),
                _bind(
                    getattr(app, "research_scope_service", None),
                    "Research_Interop.research_scope_service",
                    "ResearchScopeService",
                ),
                _bind(
                    app._tts_handler,
                    "Event_Handlers.TTS_Events.tts_events",
                    "TTSEventHandler",
                    "maintenance",
                ),
                _bind(
                    app._stts_handler,
                    "Event_Handlers.STTS_Events.stts_events",
                    "STTSEventHandler",
                    "maintenance",
                ),
            )
        )
        library = sys.modules.get("tldw_chatbook.UI.stts_profile_library")
        if library is not None:
            for screen in self.screens:
                producers.extend(
                    _bind(owner, "UI.stts_profile_library", "STTSProfileLibrary")
                    for owner in screen.query(library.STTSProfileLibrary)
                )
        await _settle_stage(producers, self.closed, deadline)
        if not await delivery.drain(delivery.owner, deadline):
            raise RecoveryRequired("runtime_work_not_settled")
        # TASK-33621.110.1: resident managed speech models hold artifact leases
        # (ADR-025/369); with their producers quiet, drop them and the leases.
        speech = sys.modules.get("tldw_chatbook.STT.speech_model_artifacts")
        await _settle_stage(
            [
                _bind(
                    None if speech is None else speech.resident_speech_models,
                    "STT.speech_model_artifacts",
                    "ResidentSpeechModels",
                )
            ],
            self.closed,
            deadline,
        )
        await _settle_stage(views, self.closed, deadline)
        await _settle_stage(
            [_bind(content_lifetime, "Backup_Recovery.local_content_lifetime", "LocalContentLifetime")],
            self.closed,
            deadline,
        )
        generated = sys.modules.get(
            "tldw_chatbook.Backup_Recovery.generated_media_lifetime"
        )
        await _settle_stage(
            [
                _bind(
                    None if generated is None else generated.participant,
                    "Backup_Recovery.generated_media_lifetime",
                    "GeneratedMediaLifetime",
                )
            ],
            self.closed,
            deadline,
        )
        # Accepted sync calls may still publish cursors/error state. Drain the
        # actual caller layers while SyncStateRepository admission remains open.
        for declarations in (
            (
                (
                    "manual_sync_control_service",
                    "Sync_Interop.manual_sync_control",
                    "ManualSyncControlService",
                ),
            ),
            (
                (
                    "local_first_sync_service",
                    "Sync_Interop.local_first_sync_service",
                    "LocalFirstSyncService",
                ),
                (
                    "sync_scope_service",
                    "Sync_Interop.sync_scope_service",
                    "SyncScopeService",
                ),
            ),
            (
                (
                    "server_sync_service",
                    "Sync_Interop.server_sync_service",
                    "ServerSyncService",
                ),
            ),
            (
                (
                    "unified_mcp_service",
                    "MCP.unified_control_plane_service",
                    "UnifiedMCPControlPlaneService",
                ),
            ),
            (
                (
                    "local_mcp_control_service",
                    "MCP.local_control_service",
                    "LocalMCPControlService",
                ),
                (
                    "server_unified_mcp_service",
                    "MCP.server_unified_service",
                    "ServerUnifiedMCPService",
                ),
            ),
        ):
            await _settle_stage(
                [
                    _bind(getattr(app, attribute, None), module, name)
                    for attribute, module, name in declarations
                ],
                self.closed,
                deadline,
            )
        # The installed service may have lazily created its client while its
        # previously accepted connect call drained. Never instantiate one here.
        local_mcp = getattr(app, "local_mcp_control_service", None)
        self._local_mcp_client = None if local_mcp is None else local_mcp.client
        await _settle_stage(
            [_bind(self._local_mcp_client, "MCP.client", "MCPClient")],
            self.closed,
            deadline,
        )
        # Bundle import/export calls the profile service, which can in turn
        # acquire TTS and managed-artifact leases. Settle each caller first.
        for hooks in (
            [
                _bind(
                    app._tts_voice_bundle_service,
                    "TTS.voice_bundle_service",
                    "TTSVoiceBundlePortabilityService",
                )
            ],
            [
                _bind(
                    app._tts_profile_service, "TTS.profile_service", "TTSProfileService"
                )
            ],
            [_bind(app.tts_service, "TTS.TTS_Generation", "TTSService", "maintenance")],
            [
                _bind(
                    app.tts_service.registry,
                    "TTS.adapter_registry",
                    "TTSAdapterRegistry",
                    "maintenance",
                ),
                _bind(
                    app.tts_service._clone_materializer,
                    "TTS.profile_reference_materialization",
                    "TTSCloneReferenceMaterializer",
                ),
                _bind(
                    app._local_stt_dispatch_coordinator,
                    "STT.dispatch_coordinator",
                    "LocalSTTDispatchCoordinator",
                    "maintenance",
                ),
            ],
            [
                _bind(
                    app._tts_profile_repository,
                    "TTS.profile_repository",
                    "TTSProfileRepository",
                )
            ],
            [
                _bind(
                    app.audio_cpp_model_install_owner,
                    "UI.Navigation.audio_cpp_model_handoff",
                    "AudioCppModelInstallOwner",
                    "maintenance",
                )
            ],
            [
                _bind(
                    app._audio_cpp_artifact_lease_coordinator,
                    "TTS.audio_cpp_artifact_dependencies",
                    "AudioCppArtifactLeaseCoordinator",
                    "maintenance",
                )
            ],
        ):
            await _settle_stage(hooks, self.closed, deadline)
        # Definitions/queued Settings and upstream producers have completed.
        # Stop the exact installed Chroma borrowers before storage admission seals.
        await _settle_stage(
            [
                _bind(
                    projection_lifetime,
                    "Backup_Recovery.rag_projection_lifetime",
                    "ChromaLifetime",
                )
            ],
            self.closed,
            deadline,
        )
        embedding = sys.modules.get("tldw_chatbook.RAG_Search.model_recovery")
        await _settle_stage(
            [
                _bind(
                    None if embedding is None else embedding.participant,
                    "RAG_Search.model_recovery",
                    "LocalEmbeddingLifetime",
                )
            ],
            self.closed,
            deadline,
        )
        if tuple(app.screen_stack) != self.screens:
            raise RecoveryRequired("runtime_screens_changed")
        if self._owner_snapshot() != self._owners:
            raise RecoveryRequired("runtime_owners_changed")
        for handler, name in (
            (app._tts_handler, "_tts_service"),
            (app._stts_handler, "_stts_service"),
        ):
            service = None if handler is None else getattr(handler, name)
            if service is not None and service is not app.tts_service:
                raise RecoveryRequired("runtime_owner_unqualified")
        if unsaved := self.unsaved_editors():
            raise _unsaved_refusal(unsaved)
        self._settled = True

    async def resume(self):
        """Reopen producers only after ordinary storage admission is restored."""
        self._check()
        cancellation = None
        if not getattr(self.pause, "_startup_retired", False):
            # Refusal may precede startup retirement or even the local pause.
            # Keep every producer closed through the native request's release.
            try:
                await _wait_for_native_readmission()
            except asyncio.CancelledError as error:
                cancellation = error
        if self.pause is not None:
            try:
                await self.pause.reacquire_startup()
            except asyncio.CancelledError as error:
                cancellation = error
            self.pause.resume()
            self.pause = None
        while self.logging_handlers:
            handler = self.logging_handlers[-1]
            type(handler)._maintenance_resume(handler)
            self.logging_handlers.pop()
        try:
            await _resume_hooks(self.closed)
        finally:
            if not self.closed:
                self._settled = False
            if cancellation is not None:
                # A still-busy resume hook may raise before returning. The
                # monitor must retain cancellation across that refused attempt
                # while it continues owning and settling the closed hooks.
                raise cancellation

    def retire_local_caches(self):
        """Fence ordinary storage, then release only this thread's owned caches."""
        from ..Logging_Config import PrivateRotatingFileHandler
        from . import storage_admission as storage
        from .participants import retire_current_thread_caches

        self._check()
        if not self._settled:
            raise RecoveryRequired("runtime_producers_not_settled")
        if self.pause is not None:
            raise RecoveryRequired("local_pause_already_active")
        self.pause = storage._begin_local_pause()
        for handler in tuple(logging.getLogger().handlers):
            if type(handler) is PrivateRotatingFileHandler:
                self.logging_handlers.append(handler)
                PrivateRotatingFileHandler._maintenance_close_admission(handler)
        retire_current_thread_caches(self.pause)

    def _require_storage_coverage(self, pause):
        """Accept only this app's live, settled coordinator and exact local gate."""
        self._check()
        if (
            not self._settled
            or self.pause is not pause
            or getattr(self.app, "_backup_runtime_maintenance", None) is not self
            or tuple(self.app.screen_stack) != self.screens
            or self._owner_snapshot() != self._owners
            or (getattr(self.app, "local_mcp_control_service", None) is not None
                and self.app.local_mcp_control_service.client is not self._local_mcp_client)
            or self.unsaved_editors()
        ):
            raise RecoveryRequired("participant_runtime_coverage_incomplete")
        if not pause.drain(time.monotonic()):
            raise RecoveryRequired("runtime_native_resources_not_settled")


async def _resume_monitor(runtime):
    """Retain the monitor task while accepted native work prevents reopening."""
    cancellation = None
    while True:
        try:
            await runtime.resume()
        except asyncio.CancelledError as error:
            cancellation = cancellation or error
            if runtime.pause is None and not runtime.closed:
                break
        except RecoveryRequired as error:
            if error.args != ("runtime_work_not_settled",) or not runtime.closed:
                raise
            # A timed-out capture is refused, but its same-task runtime owner
            # must remain available to finish native cleanup and reverse resume.
            runtime.app._backup_maintenance_error = "runtime_work_not_settled"
            hook = runtime.closed[-1]
            try:
                await hook.drain(hook.owner, time.monotonic() + 0.1)
                await asyncio.sleep(0.01)
            except asyncio.CancelledError as error:
                cancellation = cancellation or error
        else:
            break
    if cancellation is not None:
        raise cancellation


#: TASK-33560 (PERF-08 part 2), owner decision 2026-09-29: probe for native
#: maintenance intent once a second instead of ten times. Each probe re-reads the
#: registry and walks every registered root's gate chain off-loop (about 240
#: open() calls a second at 10 Hz on an idle app). A backup or restore now waits
#: at most this much longer for the app to notice it; their own admission waits
#: are 30-60 s.
MAINTENANCE_PROBE_INTERVAL_SECONDS = 1.0


async def _poll_local_pause_requested():
    """Keep native probing off-loop, retaining its resources through cancellation."""
    from . import storage_admission as storage

    completion = asyncio.create_task(asyncio.to_thread(storage._local_pause_requested))
    cancellation = None
    try:
        while not completion.done():
            try:
                await asyncio.shield(completion)
            except asyncio.CancelledError as error:
                cancellation = cancellation or error
        return completion.result()
    finally:
        # A cancelled monitor must still exit if the settled probe failed;
        # otherwise its ordinary error handler would start another probe.
        if cancellation is not None:
            raise cancellation


def _maintenance_refusal(error: BaseException) -> tuple[str, str | None]:
    """The code a view may show for a refused pause, and its fixed detail.

    ``speech_model_in_use`` (TASK-33621.110.1) carries the busy holder's
    app-owned reason as ``detail``, ``needs_user_save_discard`` the unsaved
    work's names (TASK-43700); any other refusal has none.
    """
    if type(error) is RecoveryRequired and error.args in (
        ("needs_user_save_discard",),
        ("speech_model_in_use",),
    ):
        detail = getattr(error, "detail", None)
        return error.args[0], detail if isinstance(detail, str) else None
    return "runtime_work_not_settled", None


async def monitor_app(app):
    """Yield this live app to native maintenance intent, then restore admission.

    This retained app task owns the whole pause. Native startup readmission waits
    off-loop until the exclusive capturer releases its gate; cancellation cannot
    abandon that handoff. A refused attempt waits for its intent to end before
    retrying, preserving user work and avoiding repeated pause/resume cycles.
    """
    from .participants import retire_current_thread_caches

    refused = False
    while True:
        await asyncio.sleep(MAINTENANCE_PROBE_INTERVAL_SECONDS)
        try:
            requested = await _poll_local_pause_requested()
        except (OSError, ValueError, RuntimeError):
            app._backup_maintenance_error = "admission_state_unavailable"
            continue
        if not requested:
            refused = False
            continue
        if refused:
            continue
        runtime = RuntimeMaintenance(app)
        app._backup_runtime_maintenance = runtime
        app._backup_maintenance_error = None
        app._backup_maintenance_detail = None
        try:
            deadline = time.monotonic() + 30
            await runtime.settle_producers(deadline)
            runtime.retire_local_caches()
            # Revisit: retire_local_caches keeps this thread's cache of a store
            # another thread is still operating on. The handoff tests drain the
            # same way (Tests/Backup_Recovery/test_runtime_startup_handoff.py,
            # _SCRIPT); keep the two loops alike (TASK-41117).
            while not runtime.pause.drain(time.monotonic()):
                if time.monotonic() >= deadline:
                    raise RecoveryRequired("runtime_native_resources_not_settled")
                await asyncio.sleep(0.01)
                retire_current_thread_caches(runtime.pause)
            runtime.pause.retire_startup(runtime)
        except (OSError, ValueError, RuntimeError) as error:
            # Surface actionable local refusals without propagating arbitrary
            # owner exception text into logs or the backup UI.
            (
                app._backup_maintenance_error,
                app._backup_maintenance_detail,
            ) = _maintenance_refusal(error)
            # TASK-43700: an in-process Backup stops waiting and says why.
            # Imported on a refusal, not at boot: the monitor starts before
            # _ui_ready, whose module census has no headroom (ADR-097).
            from .pause_refusals import refuse_pause

            refuse_pause(app._backup_maintenance_error, app._backup_maintenance_detail)
            refused = True
        finally:
            # The same task must retain local-pause authority throughout native
            # reacquisition; moving resume into a separate task invalidates it.
            try:
                await _resume_monitor(runtime)
            finally:
                if runtime.pause is None and not runtime.closed:
                    app._backup_runtime_maintenance = None
