# chat_rag_events.py
# Description: RAG event wiring for the Console.
#
# The scope resolution, prompt-boundary authorization and evidence capture
# logic lives in ``RAG_Search/scope_evidence.py`` and receives its services
# explicitly (TASK-36947.3, ADR-250 section 7). What stays here is the
# wiring: it reads the ``storage``, ``workspace`` and
# ``chat.citation_trace_repository`` slices from ``app.services``, finds the
# active Console session and owns the app-attached scope cache. The legacy
# chat-sidebar entry points that read the old ``#chat-rag-*`` widgets were
# retired by TASK-41048.
#
# Imports
import asyncio
import importlib
from typing import TYPE_CHECKING, Any, Optional

from loguru import logger

# Local Imports
from ...Chat.rag_scope import (
    EffectiveScope,
    RequestScopeSession,
    ScopeCache,
    request_scope_session_for,
)
from ...RAG_Search.semantic_availability import resolve_semantic_rag_service

if TYPE_CHECKING:
    from ...app import TldwCli
    from ...RAG_Search.scope_evidence import (
        LocalRagContextResult,
        ScopeResolution,
    )

# Configure logger with context
logger = logger.bind(module="chat_rag_events")


# Are the RAG dependencies available? Resolved on FIRST ASK, not at import
# (TASK-21731).
#
# This module is imported during the initial Chat screen mount (via
# `UI/Console_Modules/retrieval.py`), on the event loop, before the app is
# interactive. The probe below executes `RAG_Search.simplified` -- and with
# it `chunking_service` -> the ~15k-LOC `Chunking` engine and
# `Internal_Prompts` -- measured at 50 ms on a fast M-series box, paid by
# every user on every launch including one who never runs a retrieval.
#
# Semantics preserved exactly: the same two names are imported, the same
# `ImportError` is caught, the same warning is logged (once), and the same
# boolean is cached for the process. What moves is WHEN: the first caller
# that actually asks (`get_or_initialize_rag_service`) pays it, and a
# missing optional dependency surfaces there -- as the same `None` return
# and the same warning line -- instead of at import.
_RAG_SERVICES_AVAILABLE: Optional[bool] = None


def _rag_services_available() -> bool:
    """Whether the simplified RAG service package can be imported.

    Returns:
        ``True`` when ``RAG_Search.simplified`` resolves its constructors,
        ``False`` when it raises ``ImportError`` (missing RAG extras). The
        answer is computed once and cached for the process.
    """
    global _RAG_SERVICES_AVAILABLE
    if _RAG_SERVICES_AVAILABLE is None:
        try:
            from ...RAG_Search.simplified import (
                create_config_for_collection,  # noqa: F401
                create_rag_service,  # noqa: F401
            )

            _RAG_SERVICES_AVAILABLE = True
        except ImportError:
            logger.warning("RAG services not available")
            _RAG_SERVICES_AVAILABLE = False
    return _RAG_SERVICES_AVAILABLE


def __getattr__(name: str) -> Any:
    """Keep ``chat_rag_events.RAG_SERVICES_AVAILABLE`` readable (PEP 562).

    The flag used to be a module constant. External readers still get the
    same boolean; resolving it here means the import cost is paid by whoever
    asks rather than by every importer of this module. Note that the
    module's own functions must call ``_rag_services_available()`` -- a bare
    global lookup does not consult this hook.

    Args:
        name: Attribute being resolved.

    Returns:
        The resolved attribute value.

    Raises:
        AttributeError: For any other name, as usual.
    """
    if name == "RAG_SERVICES_AVAILABLE":
        return _rag_services_available()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Initialize/get RAG service (kept for compatibility)
async def get_or_initialize_rag_service(app: "TldwCli") -> Optional[Any]:
    """Get or initialize the RAG service.

    Resolves through the process-wide shared service
    (``RAG_Search.ingestion_indexing.get_shared_rag_service``) so search uses
    the exact same instance -- same vector store, collection, and embedding
    model -- that ingestion-time indexing writes to (task-247). First-time
    construction runs off the event loop via the shared resolver (task-250);
    callers that need the WHY on failure should call
    ``resolve_semantic_rag_service`` directly.
    """
    if not _rag_services_available():
        return None

    # Profile preference from config (first construction only; the shared
    # factory ignores the profile once the service exists).
    profile_name = None
    try:
        if hasattr(app, "config") and app.config:
            rag_config = app.config.get("rag", {})
            service_config = rag_config.get("service", {})
            profile_name = service_config.get("profile")
    except Exception:
        logger.debug(
            "RAG profile preference unavailable; reason=profile_config_read_failure"
        )

    service, _reason = await resolve_semantic_rag_service(app, profile_name)
    return service


def _active_console_session(app: "TldwCli") -> Optional[Any]:
    """Return the active native-Console chat session object, or ``None``.

    Conversation identity for RAG-scope resolution must come from the native
    Console's own session state (``ConsoleChatSession.persisted_conversation_id``)
    -- never the legacy ``app.current_chat_conversation_id`` /
    ``app.current_chat_active_character_data`` reactives, which native
    Console never writes (the documented bug class also called out in
    ``UI/Screens/chat_screen.py``'s dictionary-summary comment: those
    reactives are written only by the legacy sidebar chat flow in this same
    ``chat_events.py`` module).

    Sourced via ``app.screen`` (the same ``isinstance(self.screen,
    ChatScreen)`` pattern ``app.py`` already uses elsewhere) rather than a
    dedicated attribute, since no such attribute exists on the app today.
    Any missing piece along the way (no active screen, not the Console
    screen, no store, no active session) degrades to ``None``; this function
    never raises.

    Args:
        app: The running app instance.

    Returns:
        The active ``ConsoleChatSession``, or ``None``.
    """
    try:
        from ...UI.Screens.chat_screen import ChatScreen
    except Exception:
        return None
    try:
        screen = getattr(app, "screen", None)
    except Exception:
        logger.debug(
            "RAG session lookup unavailable; reason=active_screen_read_failure"
        )
        return None
    if not isinstance(screen, ChatScreen):
        return None
    store = getattr(screen, "_console_chat_store", None)
    if store is None:
        return None
    session_id = getattr(store, "active_session_id", None)
    if not session_id:
        return None
    try:
        for session in store.sessions():
            if session.id == session_id:
                return session
    except Exception:
        logger.debug(
            "RAG session lookup unavailable; reason=active_session_read_failure"
        )
    return None


def _capture_request_scope_session(app: "TldwCli") -> "RequestScopeSession | None":
    """Copy the active session identity before retrieval can change it."""
    return request_scope_session_for(_active_console_session(app))


def _scope_cache_for(app: "TldwCli") -> ScopeCache:
    """Return (creating if needed) the per-app ``ScopeCache`` instance.

    Attached directly to ``app`` rather than a module-level singleton: a
    module-level cache would persist for the lifetime of the test process
    and risk a stale hit leaking between unrelated tests that happen to
    reuse the same conversation/workspace id and stamp literals. Attaching
    it to ``app`` gives each running app (and each test's app double) its
    own cache, matching the design spec's "cached per session" contract.
    Falls back to a fresh, unattached cache (no persistence across calls,
    but never raises) if ``app`` refuses the attribute assignment.

    Args:
        app: The running app instance (or a test double).

    Returns:
        A ``ScopeCache`` instance to consult/populate for this ``app``.
    """
    cache = getattr(app, "_console_rag_scope_cache", None)
    if isinstance(cache, ScopeCache):
        return cache
    cache = ScopeCache()
    try:
        app._console_rag_scope_cache = cache
    except Exception:
        pass
    return cache


async def resolve_scope_for_session(
    app: "TldwCli",
    session: Optional[Any],
    *,
    use_cache: bool = True,
    retain_display_reads: bool = False,
) -> "ScopeResolution":
    """Resolve ``session``'s RAG retrieval scope with the app's services.

    The resolution itself is ``RAG_Search.scope_evidence.
    resolve_scope_for_session`` (patch that name to reach the logic); this
    wrapper supplies the ``storage`` and ``workspace`` slices from
    ``app.services`` and the app-attached ``ScopeCache``.

    Args:
        app: The running app; only ``app.services`` and its scope cache are
            read.
        session: The Console session to resolve scope for, or ``None`` (no
            active session, unscoped with no DB work).
        use_cache: Whether to consult and populate the scope cache. Pass
            ``False`` at a provider prompt boundary.
        retain_display_reads: Console display workers retain each stock
            finite read before propagating cancellation.

    Returns:
        The raw conversation and workspace scopes and the resolved
        ``EffectiveScope``.
    """
    from ...RAG_Search import scope_evidence

    services = app.services
    return await scope_evidence.resolve_scope_for_session(
        services.storage,
        services.workspace,
        session,
        scope_cache=lambda: _scope_cache_for(app),
        use_cache=use_cache,
        retain_display_reads=retain_display_reads,
    )


async def resolve_effective_scope_for_chat(
    app: "TldwCli", *, use_cache: bool = True
) -> EffectiveScope:
    """Resolve the RAG retrieval scope for the message about to be sent.

    Conversation identity comes from the active native-Console session's
    ``persisted_conversation_id`` (see ``_active_console_session``).
    Workspace identity comes from that same session's ``workspace_id``
    (task-13, Phase 3 of the rag-scope-narrowing program -- previously
    always unset here). See ``resolve_scope_for_session`` for the full
    resolution contract (in-memory-DB guards, ``ScopeCache`` consultation).

    Args:
        app: The running app instance.
        use_cache: Whether to use the retrieval/display scope cache. Pass
            ``False`` at a provider prompt boundary.

    Returns:
        The resolved ``EffectiveScope`` -- ``state == "unscoped"`` (with no
        DB work at all) whenever there is no active Console session, no
        conversation scope, and no workspace scope, matching
        ``resolve_effective_scope``'s own both-``None`` contract.
    """
    session = _active_console_session(app)
    resolution = await resolve_scope_for_session(app, session, use_cache=use_cache)
    return resolution.effective


# Deprecated: kept as a module-level alias to the public name above so any
# caller still referencing the old private spelling (e.g. via
# `chat_rag_events._resolve_effective_scope_for_chat`) keeps working. New
# code should import `resolve_effective_scope_for_chat` directly.
_resolve_effective_scope_for_chat = resolve_effective_scope_for_chat


async def capture_console_staged_evidence_for_chat(
    app: "TldwCli",
    launch: Any,
    *,
    user_message: str,
) -> "LocalRagContextResult":
    """Capture Console-staged local evidence with the app's services.

    The capture itself is ``RAG_Search.scope_evidence.
    capture_console_staged_evidence``; this wrapper supplies the ``storage``,
    ``workspace`` and citation trace repository from ``app.services`` and
    authorizes against the active Console session.

    Args:
        app: The running app; ``app.services`` and the active Console
            session are read.
        launch: Current ``ConsoleLiveWorkLaunch``-like staged context.
        user_message: Current Console draft, used only when the staged bundle
            has no retrieval query.

    Returns:
        Exact provider context, an optional request-local citation builder,
        its prompt-evidence-set ID and the repair contract; empty fields when
        nothing is authorized or recorded.
    """
    services = app.services
    request_session = (
        _capture_request_scope_session(app) if launch is not None else None
    )
    # Loading optional RAG code must not block the UI or change request authority.
    scope_evidence = await asyncio.to_thread(
        importlib.import_module, "tldw_chatbook.RAG_Search.scope_evidence"
    )
    return await scope_evidence.capture_console_staged_evidence(
        services.storage,
        services.workspace,
        services.chat.citation_trace_repository,
        launch,
        user_message=user_message,
        active_session=lambda: request_session,
    )


async def capture_console_prepared_evidence_for_chat(
    app: "TldwCli",
    bundle: Any,
    *,
    user_message: str,
    session: Any = None,
) -> "LocalRagContextResult":
    """Capture an Automatic send's prepared bundle with the app's services.

    The capture itself is ``RAG_Search.scope_evidence.
    capture_console_prepared_evidence``; this wrapper supplies the
    ``storage``, ``workspace`` and citation trace repository from
    ``app.services``.

    Args:
        app: The running app; ``app.services`` is read, and the active Console
            session only when ``session`` yields no scope identity.
        bundle: The ``EvidenceBundle`` an Automatic preparation produced.
        user_message: The executed draft, used when the bundle has no query.
        session: The turn's own Console session, which authorizes the
            evidence even after a tab switch.

    Returns:
        The same contract as ``capture_console_staged_evidence_for_chat``.
    """
    services = app.services
    request_session = request_scope_session_for(session) if bundle is not None else None
    if request_session is None and bundle is not None:
        request_session = _capture_request_scope_session(app)
    scope_evidence = await asyncio.to_thread(
        importlib.import_module, "tldw_chatbook.RAG_Search.scope_evidence"
    )
    return await scope_evidence.capture_console_prepared_evidence(
        services.storage,
        services.workspace,
        services.chat.citation_trace_repository,
        bundle,
        user_message=user_message,
        session=request_session,
        active_session=lambda: request_session,
    )


async def note_unrecorded_citation_evidence(
    app: "TldwCli", result: Any, session_id: Any
) -> None:
    """Note a turn whose Library evidence went out with no citation record.

    TASK-33620.8.3: when citation records are off (not a keyring problem), an
    install still carrying the old shipped ``canonical_writes_enabled = false``
    is asked once, after this turn's reply, whether to keep records. The
    runtime calls this with the turn's own session after either capture.

    Args:
        app: The running app; ``app.services`` supplies the citation
            trace repository.
        result: The capture's ``LocalRagContextResult``.
        session_id: The turn's Console session.
    """

    if getattr(result, "citation_builder", None) is not None or not getattr(
        result, "context", None
    ):
        return
    try:  # the repository the capture itself used (ADR-250 services)
        repository = app.services.chat.citation_trace_repository
    except AttributeError:
        return
    if getattr(repository, "fingerprint_key_state", None) != "writes_disabled":
        return
    from ...Chat.citation_records_choice import note_unrecorded_library_evidence

    await note_unrecorded_library_evidence(repository, session_id)
