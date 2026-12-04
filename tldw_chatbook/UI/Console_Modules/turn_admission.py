"""Read a Console send's service-owned turn authority off the UI pump (TASK-33620.15).

Measured before this change (mounted harness, one send, the main thread
sampled every 1 ms): the turn configuration builder
(``ConsoleSessionController._build_console_turn_execution_context``) took
531 ms on a cold first send -- RAG profile depth 288 ms, the MCP definition
maximum 114 ms, the scratch space 53 ms, the skill catalog 45 ms, project
authority 30 ms -- and 25-28 ms warm (the MCP maximum alone 22 ms). Live
(Anthropic haiku, 160x45), a first send's builder held the UI pump for
613 ms, mostly in the MCP store's storage-admission checks. Every one of
those reads services, files and databases; none reads the Console store.

So those reads -- the ones below -- run on a worker thread right before the
synchronous stretch that re-checks the send gate, builds the snapshot and
accepts the turn. That stretch is unchanged: the builder still reads the
store there, and it uses the precaptured values only when the session inputs
they were read for still match, otherwise it reads them inline as before. A
precapture that fails is dropped, so any error surfaces where it did before.

Imported on the first send only (ADR-097 boot census).
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
from collections.abc import Iterator, Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from tldw_chatbook.Chat.console_chat_controller import (
    capture_character_authority,
    capture_mcp_definition_maximum,
    capture_project_instruction_authority,
    capture_prompt_transform_inputs,
    capture_skill_context_maximum,
)
from tldw_chatbook.Chat.console_turn_context import (
    capture_change_review_admission,
    resolve_turn_persona_policy_rules,
    resolve_turn_tool_policy_profile_id,
)
from tldw_chatbook.config import coerce_bool_setting


@dataclass(frozen=True, slots=True)
class TurnAuthority:
    """The service-owned values one turn's snapshot freezes."""

    key: tuple[Any, ...]
    project_authority: Any
    workspace_roots: tuple[Any, ...]
    change_review_root_aliases: tuple[str, ...]
    change_review_skipped_roots: tuple[Any, ...]
    tool_policy_profile_id: str
    persona_policy_rules: tuple[Mapping[str, Any], ...]
    mcp_definition_maximum: dict[str, str]
    scratch_space: Any
    character_authority: Any
    prompt_transform_inputs: dict[str, Any]
    skill_context_maximum: dict[str, Any]
    rag_top_k: Any


@dataclass(frozen=True, slots=True)
class _OwnedTurnPreparation:
    owner: Any
    session_id: str
    configuration: Any
    check: Any


def prepared_configuration_for(owner, session_id):
    """Return the same checked configuration throughout one dispatch attempt."""
    prepared = _PRECAPTURED.get()
    if not isinstance(prepared, _OwnedTurnPreparation):
        return None
    if prepared.owner is not owner or prepared.session_id != session_id:
        raise RuntimeError("Console preparation source changed; Send again.")
    prepared.check()
    return prepared.configuration


@dataclass(frozen=True, slots=True)
class AuthorityInputs:
    """What the authority is read for, taken from the store on the UI pump."""

    session_id: str
    session: Any
    workspace_id: str | None
    include_bindings: bool
    character_repository: Any

    @property
    def key(self) -> tuple[Any, ...]:
        """Every session value a capture below reads, for the staleness check."""
        session = self.session
        return (
            self.session_id,
            self.workspace_id,
            self.include_bindings,
            session.workspace_id,
            session.project_instruction_state,
            session.assistant_kind,
            session.assistant_id,
            session.assistant_authority_id,
            session.runtime_backend,
            session.character_id,
            session.identity_revision,
            session.persisted_conversation_id,
            session.conversation_binding_revision,
        )


#: The authority precaptured for the turn being launched in this context.
_PRECAPTURED: ContextVar[TurnAuthority | None] = ContextVar(
    "console_turn_authority", default=None
)


def authority_inputs(controller: Any, session_id: str) -> AuthorityInputs:
    """Read the authority's inputs from the store, as the builder does.

    Args:
        controller: The Console session controller.
        session_id: The owning session.

    Returns:
        The inputs; the session is a shallow copy, so a worker never reads the
        live store record.
    """
    app_config = controller._provider_readiness_app_config()
    console_config = (
        app_config.get("console", {}) if isinstance(app_config, Mapping) else {}
    )
    if not isinstance(console_config, Mapping):
        console_config = {}
    store = controller._ensure_console_chat_store()
    session = next(item for item in store.sessions() if item.id == session_id)
    include_bindings = bool(
        console_live_runtime_enabled(
            getattr(controller.app_instance, "app_config", None), console_config
        )
        and not store.session_one_shot_prefill(session_id)
        and session.assistant_kind != "character"
    )
    repository = getattr(
        (
            controller._ensure_console_chat_controller()
            if hasattr(controller, "_ensure_console_chat_controller_fn")
            else None
        ),
        "_visual_identity_repository",
        None,
    )
    return AuthorityInputs(
        session_id=session_id,
        session=copy.copy(session),
        workspace_id=store.session_workspace_id(session_id),
        include_bindings=include_bindings,
        character_repository=repository,
    )


def capture_authority(controller: Any, inputs: AuthorityInputs, *, mcp_definition_maximum: Mapping[str, str] | None = None) -> TurnAuthority:
    """Read every service-owned value the turn snapshot freezes.

    Touches no store and no widget, so it may run on a worker thread.
    """
    app = getattr(controller, "app_instance", None)
    from functools import partial
    from inspect import getattr_static

    from tldw_chatbook.Chat.console_configuration_capture import (
        _has_managed_console_runtime,
    )

    scratch = getattr_static(controller, "_scratch_snapshot_provider", None)
    screen = (
        scratch.args[0] if type(scratch) is partial and len(scratch.args) == 1 else None
    )
    if (
        _has_managed_console_runtime(app)
        or screen is not None
        and getattr_static(screen, "_console_runtime", None) is not None
    ):
        raise RuntimeError("Console preparation source unavailable; Send again.")
    from tldw_chatbook.DB.base_db import operation_owned_connection

    registry = getattr(app, "workspace_registry_service", None)
    with operation_owned_connection(getattr(registry, "db", None)):
        session = inputs.session
        roots, aliases, skipped = capture_change_review_admission(
            app, inputs.workspace_id
        )
        if mcp_definition_maximum is None:
            mcp_definition_maximum = capture_mcp_definition_maximum(app)
        return TurnAuthority(
            key=inputs.key,
            project_authority=capture_project_instruction_authority(
                session,
                getattr(app, "workspace_registry_service", None),
                include_bindings=inputs.include_bindings,
            ),
            workspace_roots=roots,
            change_review_root_aliases=aliases,
            change_review_skipped_roots=skipped,
            tool_policy_profile_id=resolve_turn_tool_policy_profile_id(
                app, inputs.workspace_id
            ),
            persona_policy_rules=resolve_turn_persona_policy_rules(app, session),
            mcp_definition_maximum=mcp_definition_maximum,
            scratch_space=controller._scratch_snapshot_provider(inputs.session_id),
            character_authority=capture_character_authority(
                session, inputs.character_repository
            ),
            prompt_transform_inputs=capture_prompt_transform_inputs(app, session),
            skill_context_maximum=capture_skill_context_maximum(
                app, inputs.workspace_id
            ),
            rag_top_k=controller._rag_top_k_accessor(),
        )


def authority_for(controller: Any, inputs: AuthorityInputs, *, mcp_definition_maximum: Mapping[str, str] | None = None) -> TurnAuthority:
    """The precaptured authority when its inputs still match, else a fresh read."""
    precaptured = _PRECAPTURED.get()
    if precaptured is not None and precaptured.key == inputs.key:
        return precaptured
    return capture_authority(controller, inputs, mcp_definition_maximum=mcp_definition_maximum)


async def precapture(controller: Any, session_id: str) -> TurnAuthority | None:
    """Read the authority on a worker thread; ``None`` if anything failed.

    Args:
        controller: The Console session controller.
        session_id: The owning session.

    Returns:
        The authority, or ``None`` so the builder reads it inline and raises
        any error where it always did.
    """
    from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker

    try:
        inputs = authority_inputs(controller, session_id)
    except Exception:  # noqa: BLE001 -- the builder reports it at admission
        return None
    try:
        return await asyncio.to_thread(
            run_finite_local_worker, capture_authority, controller, inputs
        )
    except Exception:  # noqa: BLE001 -- the builder reports it at admission
        return None


@contextlib.contextmanager
def applied(authority: TurnAuthority | None) -> Iterator[None]:
    """Offer ``authority`` to the snapshot builds made inside this block."""
    reset = _PRECAPTURED.set(authority)
    try:
        yield
    finally:
        _PRECAPTURED.reset(reset)


# Bind the current authority producers where they are defined/imported, before
# a custom callback can be mistaken for the standard worker-safe producer.
_CONSOLE_POLICY_PRODUCERS = tuple(
    (name, callback, callback.__code__, callback.__defaults__, callback.__kwdefaults__)
    for name, callback in (
        ("resolve_turn_tool_policy_profile_id", resolve_turn_tool_policy_profile_id),
        ("resolve_turn_persona_policy_rules", resolve_turn_persona_policy_rules),
    )
)


def policy_producers_current() -> bool:
    """Custom authority producers retain the preceding caller-affinity route."""
    return all(
        globals().get(name) is callback
        and callback.__code__ is code
        and callback.__defaults__ is defaults
        and callback.__kwdefaults__ is kwdefaults
        for name, callback, code, defaults, kwdefaults in _CONSOLE_POLICY_PRODUCERS
    )


def console_live_runtime_enabled(
    resident_config: object, fallback_console: Mapping[str, Any]
) -> bool:
    """Honor the live runtime switch without replacing other captured settings."""
    resident_console = (
        resident_config.get("console", {})
        if isinstance(resident_config, Mapping)
        else {}
    )
    flag = (
        resident_console["agent_runtime"]
        if isinstance(resident_console, Mapping) and "agent_runtime" in resident_console
        else fallback_console.get("agent_runtime", True)
    )
    return coerce_bool_setting(flag, True)


def select_configuration_values(self, session_id: str, *, scratch_owner):
    """Select detached view values only for the qualified stock capture route."""
    from functools import partial

    from tldw_chatbook.Chat.console_configuration_preparation import (
        ConsoleTurnCaptureSelection,
    )
    from tldw_chatbook.UI.Screens.settings_library_rag_defaults import (
        load_direct_library_tools,
    )

    from .session import (
        DEFAULT_CONSOLE_PROJECT_INSTRUCTIONS_MAX_BYTES,
        MAX_CONSOLE_PROJECT_INSTRUCTIONS_MAX_BYTES,
        MIN_CONSOLE_PROJECT_INSTRUCTIONS_MAX_BYTES,
        _console_global_user_display_name,
        coerce_int_setting,
    )
    from .wiring import _STOCK_CONSOLE_SCRATCH_SNAPSHOT

    scratch = self._scratch_snapshot_provider
    scratch_function, scratch_code = _STOCK_CONSOLE_SCRATCH_SNAPSHOT
    if (
        type(scratch) is not partial
        or scratch.func is not scratch_function
        or scratch_function.__code__ is not scratch_code
        or len(scratch.args) != 1
        or scratch.keywords
    ):
        return None
    if not policy_producers_current():
        return None
    screen = scratch.args[0]
    if (
        getattr(screen, "_session", None) is not self
        or screen.app_instance is not self.app_instance
    ):
        return None
    runtime = screen._console_runtime()
    if runtime._scratch_spaces is not scratch_owner:
        return None
    app_config = self._provider_readiness_app_config()
    selection = self._build_provider_selection_fn(session_id)
    console_config = (
        app_config.get("console", {}) if isinstance(app_config, Mapping) else {}
    )
    if not isinstance(console_config, Mapping):
        console_config = {}
    store = self._ensure_console_chat_store()
    session = next((row for row in store.sessions() if row.id == session_id), None)
    if session is None:
        raise KeyError(session_id)
    agent_runtime_enabled = console_live_runtime_enabled(
        getattr(self.app_instance, "app_config", None), console_config
    )
    presentation_context = store.presentation_context(
        session_id, _console_global_user_display_name(app_config)
    )
    rag_defaults = {"source_types": tuple(self._rag_source_types_accessor())}
    if not stock_rag_depth_current(self):
        rag_defaults["top_k"] = self._rag_top_k_accessor()
    return ConsoleTurnCaptureSelection(
        provider_selection=selection,
        presentation_context=presentation_context,
        rag_defaults=rag_defaults,
        tool_configuration={
            "session_ephemeral": bool(session.ephemeral),
            "agent_runtime_enabled": agent_runtime_enabled,
            "native_tool_calls_enabled": coerce_bool_setting(
                console_config.get("native_tool_calls", True), True
            ),
            "local_tools_enabled": coerce_bool_setting(
                console_config.get("local_tools_enabled", False), False
            ),
            "direct_library_tools": load_direct_library_tools(app_config),
            "project_instructions_startup_max_bytes": coerce_int_setting(
                console_config.get(
                    "project_instructions_startup_max_bytes",
                    DEFAULT_CONSOLE_PROJECT_INSTRUCTIONS_MAX_BYTES,
                ),
                DEFAULT_CONSOLE_PROJECT_INSTRUCTIONS_MAX_BYTES,
                minimum=MIN_CONSOLE_PROJECT_INSTRUCTIONS_MAX_BYTES,
                maximum=MAX_CONSOLE_PROJECT_INSTRUCTIONS_MAX_BYTES,
            ),
            "project_instructions_nested_max_bytes": coerce_int_setting(
                console_config.get(
                    "project_instructions_nested_max_bytes",
                    DEFAULT_CONSOLE_PROJECT_INSTRUCTIONS_MAX_BYTES,
                ),
                DEFAULT_CONSOLE_PROJECT_INSTRUCTIONS_MAX_BYTES,
                minimum=MIN_CONSOLE_PROJECT_INSTRUCTIONS_MAX_BYTES,
                maximum=MAX_CONSOLE_PROJECT_INSTRUCTIONS_MAX_BYTES,
            ),
            "exchange_capture_enabled": coerce_bool_setting(
                console_config.get("exchange_capture", True), True
            ),
        },
        skill_workspace_id=None,
        project_bindings_eligible=bool(
            agent_runtime_enabled
            and not store.session_one_shot_prefill(session_id)
            and session.assistant_kind != "character"
        ),
        agent_runtime_enabled=agent_runtime_enabled,
    )


def stock_rag_depth_current(owner) -> bool:
    """Qualify the stock profile read for the existing configuration worker."""
    from tldw_chatbook.Library import library_rag_state

    from ..Screens import chat_screen

    read_depth, code = chat_screen._CONSOLE_RAG_DEPTH_DELEGATE
    return (
        owner._rag_top_k_accessor is chat_screen._CONSOLE_RAG_DEPTH_READERS[0][0]
        and chat_screen.library_rag_profile_top_k is read_depth
        and library_rag_state.library_rag_profile_top_k is read_depth
        and read_depth.__code__ is code
        and all(
            getattr(chat_screen, function.__name__, None) is function
            and function.__code__ is code
            for function, code in chat_screen._CONSOLE_RAG_DEPTH_READERS
        )
    )


_CONSOLE_SELECTION_SOURCES = tuple(
    (name, callback, callback.__code__, callback.__defaults__, callback.__kwdefaults__)
    for name, callback in (
        ("select_configuration_values", select_configuration_values),
        ("stock_rag_depth_current", stock_rag_depth_current),
        ("console_live_runtime_enabled", console_live_runtime_enabled),
        ("policy_producers_current", policy_producers_current),
    )
)


def stock_mounted_capture(owner):
    """Return ``(selector, still_stock)`` when ``owner`` carries the stock capture seam.

    Chat asks this instead of comparing code objects against UI-private
    snapshots. ``still_stock(adapter)`` re-checks the same callbacks later.
    Returns ``None`` for a substituted selector or selection source.
    """
    from types import MethodType

    from .session import _CONSOLE_TURN_CAPTURE_SELECTOR
    from .wiring import _STOCK_CONSOLE_SCRATCH_SNAPSHOT

    selector = owner._build_console_turn_capture_selection
    function, code = _CONSOLE_TURN_CAPTURE_SELECTOR
    if not (
        type(selector) is MethodType
        and selector.__self__ is owner
        and selector.__func__ is function
        and function.__code__ is code
    ):
        return None
    scratch_function, scratch_code = _STOCK_CONSOLE_SCRATCH_SNAPSHOT
    sources = _CONSOLE_SELECTION_SOURCES

    def sources_current():
        return all(
            globals().get(name) is callback
            and callback.__code__ is original_code
            and callback.__defaults__ is defaults
            and callback.__kwdefaults__ is kwdefaults
            for name, callback, original_code, defaults, kwdefaults in sources
        )

    if not sources_current():
        return None

    def still_stock(adapter):
        return (
            function.__code__ is code
            and getattr(adapter, "func", None) is scratch_function
            and scratch_function.__code__ is scratch_code
            and sources_current()
        )

    return selector, still_stock


def is_stock_session_provider(provider) -> bool:
    """True when ``provider`` is the stock bound execution-context builder."""
    from .session import _CONSOLE_TURN_CONTEXT_BUILDER, ConsoleSessionController

    return (
        type(getattr(provider, "__self__", None)) is ConsoleSessionController
        and getattr(provider, "__func__", None) is _CONSOLE_TURN_CONTEXT_BUILDER
    )
