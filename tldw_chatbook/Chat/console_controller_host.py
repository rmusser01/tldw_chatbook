"""What the Console chat controller receives instead of the app (TASK-36947.4.3).

ADR-250 section 7: the controller receives a frozen ``ConsoleControllerHost``
carrying the service members it reads (taken from ``app.services`` where it is
built) and narrow callables for the UI capabilities and app state the bundle
does not hold. Members keep their app alias names so duck-typed turn-context
readers (``resolve_turn_tool_policy_profile_id``, ``capture_console_turn_configuration``,
etc.) accept a host where they previously accepted the app.
"""

from __future__ import annotations

import functools
import inspect
import threading
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

#: Each bundle member the controller reads: its ``ApplicationServices`` slice
#: and field. ``raw_cli_runtime`` (ADR-250 rule 4) is passed in by the runtime.
MEMBER_SOURCES = {
    "unified_mcp_service": ("mcp", "unified_mcp_service"),
    "workspace_registry_service": ("workspace", "workspace_registry_service"),
    "change_review_consent_service": ("workspace", "change_review_consent_service"),
    "chachanotes_db": ("storage", "chachanotes"),
    "local_character_persona_service": ("character_persona", "local"),
    "prompt_scope_service": ("prompts", "scope"),
    "subscriptions_db": ("watchlists", "subscriptions_db"),
    "local_watchlists_service": ("watchlists", "local"),
    "watchlist_bundle_service": ("watchlists", "watchlist_bundle_service"),
    "library_rag_search_service": ("library", "library_rag_search_service"),
    "conversation_local_marks_service": ("chat", "conversation_local_marks_service"),
}


def _return_false() -> bool:
    return False


def _return_none() -> Any:
    return None


def _return_zero() -> int:
    return 0


def _return_default(default: Any = None) -> Any:
    return default


@dataclass(frozen=True, slots=True, kw_only=True)
class ConsoleControllerHost:
    """Members and narrow callables the controller's host app supplies.

    Every field is optional. A missing member or capability is ``None``, and
    a reader without an app returns what ``getattr``'s default returned, so
    a controller built without a host behaves as one without an app did.
    """

    # False only for NO_HOST (a controller constructed with no host/app).
    has_host: bool = False
    # Service members, from ``app.services`` (``raw_cli_runtime`` is rule 4).
    unified_mcp_service: Any = None
    workspace_registry_service: Any = None
    change_review_consent_service: Any = None
    chachanotes_db: Any = None
    local_character_persona_service: Any = None
    prompt_scope_service: Any = None
    subscriptions_db: Any = None
    local_watchlists_service: Any = None
    watchlist_bundle_service: Any = None
    library_rag_search_service: Any = None
    conversation_local_marks_service: Any = None
    raw_cli_runtime: Any = None
    # UI capabilities (ADR-250 section 7).
    notify: Callable[..., Any] | None = None
    has_notify: Callable[[], bool] | None = None
    call_from_thread: Callable[..., Any] | None = None
    post_message: Callable[[Any], Any] | None = None
    on_ui_thread: Callable[[], bool] = _return_false
    is_headless: Callable[[], bool] = _return_false
    app_cannot_answer: Callable[[], bool] = _return_false
    has_served_relay_publisher: Callable[[], bool] = _return_false
    set_console_attention: Callable[[int], None] | None = None
    bell: Callable[[], None] | None = None
    read_current_screen: Callable[[], Any] | None = None
    push_screen: Callable[[Any], Awaitable[Any]] | None = None
    # The fleet wake's durable unseen-completion mark (Chat/console_fleet_attention).
    set_fleet_unseen_completion: Callable[[str], bool] | None = None
    clear_fleet_unseen_completion: Callable[[str], bool] | None = None
    # Readers of app state the bundle does not hold, read when used.
    read_app_config: Callable[..., Any] = _return_default
    read_skills_scope_service: Callable[[], Any] = _return_none
    read_local_skills_service: Callable[[], Any] = _return_none
    read_calendar_scope_service: Callable[[], Any] = _return_none
    read_settings_durability_owner: Callable[[], Any] = _return_none
    read_new_chat_default_generation: Callable[[], Any] = _return_zero
    read_watchlists_operation_coordinator: Callable[[], Any] = _return_none
    read_watchlists_command_service: Callable[[], Any] = _return_none
    read_personal_context_service: Callable[[], Any] | None = None
    read_console_runtime: Callable[[], Any] = _return_none
    read_console_runtime_static: Callable[[], Any] = _return_none
    # Operations anchored on the app (ADR-250 rule 5 keeps the skills stack there).
    send_refusal: Callable[[str | None], Awaitable[str | None]] | None = None
    publish_cold_skill_trust: Callable[[], Awaitable[None]] | None = None
    capture_turn_configuration: Callable[..., Awaitable[Any]] | None = None
    remember_pending_mcp_capture: Callable[..., None] | None = None
    capture_run_tool_read: Callable[..., Any] | None = None
    preflight_tool_surface: Callable[..., Awaitable[Any]] | None = None
    read_project_index_service: Callable[[], Any] | None = None
    read_project_index_key: Callable[[str, str, Any], Any] | None = None
    publish_mcp_inspector_counts: Callable[..., None] | None = None
    publish_selected_tool_count: Callable[[str, int], None] | None = None

    @property
    def skills_scope_service(self) -> Any:
        """The app's lazily built skills scope (duck-typed capture reader)."""
        return self.read_skills_scope_service()

    @property
    def local_skills_service(self) -> Any:
        """The app's lazily built local skills service (duck-typed reader)."""
        return self.read_local_skills_service()

    @property
    def app_config(self) -> Any:
        """The app's current configuration mapping (duck-typed reader)."""
        return self.read_app_config(None)

    @property
    def console_runtime(self) -> Any:
        """The app's current console runtime (duck-typed reader)."""
        return self.read_console_runtime()


def is_console_controller_host(value: Any) -> bool:
    """Whether ``value`` is a ``ConsoleControllerHost`` or a host-shaped proxy."""
    return isinstance(value, ConsoleControllerHost) or callable(
        getattr(type(value), "read_console_runtime_static", None)
    )


def read_static_consent_service(app: Any) -> Any:
    """Read ``change_review_consent_service`` without triggering a lazy property."""
    if is_console_controller_host(app):
        return app.change_review_consent_service
    return inspect.getattr_static(app, "change_review_consent_service", None)


def read_static_console_runtime(app: Any) -> Any:
    """Read ``console_runtime`` without triggering a lazy property."""
    if is_console_controller_host(app):
        return app.read_console_runtime_static()
    return inspect.getattr_static(app, "console_runtime", None)


def controller_members(services: Any) -> dict[str, Any]:
    """Take the controller's members from an ``ApplicationServices`` bundle."""
    if services is None:
        return {}
    return {
        name: getattr(getattr(services, slice_name, None), field, None)
        for name, (slice_name, field) in MEMBER_SOURCES.items()
    }


def controller_host_for_app(app: Any, **members: Any) -> ConsoleControllerHost | None:
    """Build the production host: members from ``app.services``, callables over ``app``.

    ``None`` without an app. An app double that never published a bundle gets
    no members, as a controller with no services had before.
    """
    if app is None:
        return None
    try:
        services = app.services
    except AttributeError:
        services = None
    return console_controller_host(app, **{**controller_members(services), **members})


def console_controller_host(app: Any, **members: Any) -> ConsoleControllerHost:
    """Build the host's callables over ``app`` around the given members."""
    return ConsoleControllerHost(
        has_host=True,
        **members,
        notify=functools.partial(_notify_app, app),
        has_notify=lambda: callable(getattr(app, "notify", None)),
        call_from_thread=(
            functools.partial(_call_from_thread, app)
            if callable(getattr(app, "call_from_thread", None))
            else None
        ),
        post_message=functools.partial(_post_message, app),
        on_ui_thread=lambda: threading.get_ident() == getattr(app, "_thread_id", None),
        is_headless=lambda: bool(getattr(app, "is_headless", False)),
        app_cannot_answer=functools.partial(_app_cannot_answer, app),
        has_served_relay_publisher=functools.partial(_has_served_relay_publisher, app),
        set_console_attention=functools.partial(_set_console_attention, app),
        bell=functools.partial(_ring_bell, app),
        read_current_screen=functools.partial(_read_current_screen, app),
        push_screen=functools.partial(_push_screen, app),
        set_fleet_unseen_completion=functools.partial(_fleet_mark, "set", app),
        clear_fleet_unseen_completion=functools.partial(_fleet_mark, "clear", app),
        read_app_config=lambda default=None: getattr(app, "app_config", default),
        read_skills_scope_service=lambda: getattr(app, "skills_scope_service", None),
        read_local_skills_service=lambda: getattr(app, "local_skills_service", None),
        read_calendar_scope_service=lambda: getattr(
            app, "calendar_scope_service", None
        ),
        read_settings_durability_owner=lambda: getattr(
            app, "console_settings_durability_owner", None
        ),
        read_new_chat_default_generation=lambda: getattr(
            app, "console_new_chat_default_generation", 0
        ),
        read_watchlists_operation_coordinator=lambda: getattr(
            app, "watchlists_operation_coordinator", None
        ),
        read_watchlists_command_service=lambda: getattr(
            app, "watchlists_command_service", None
        ),
        read_personal_context_service=(
            functools.partial(_read_personal_context_service, app)
            if callable(getattr(app, "get_personal_context_service", None))
            else None
        ),
        read_console_runtime=lambda: getattr(app, "console_runtime", None),
        read_console_runtime_static=lambda: inspect.getattr_static(
            app, "console_runtime", None
        ),
        send_refusal=functools.partial(_send_refusal, app),
        publish_cold_skill_trust=functools.partial(_publish_cold_skill_trust, app),
        capture_turn_configuration=functools.partial(_capture_turn_configuration, app),
        remember_pending_mcp_capture=functools.partial(
            _remember_pending_mcp_capture, app
        ),
        capture_run_tool_read=functools.partial(_capture_run_tool_read, app),
        preflight_tool_surface=functools.partial(_preflight_tool_surface, app),
        read_project_index_service=functools.partial(_project_index_service, app),
        read_project_index_key=functools.partial(_project_index_key, app),
        publish_mcp_inspector_counts=functools.partial(
            _publish_mcp_inspector_counts, app
        ),
        publish_selected_tool_count=functools.partial(
            _publish_selected_tool_count, app
        ),
    )


def _notify_app(app: Any, *args: Any, **kwargs: Any) -> Any:
    notify = getattr(app, "notify", None)
    if callable(notify):
        return notify(*args, **kwargs)
    return None


def _call_from_thread(app: Any, *args: Any, **kwargs: Any) -> Any:
    call_from_thread = getattr(app, "call_from_thread", None)
    if callable(call_from_thread):
        return call_from_thread(*args, **kwargs)
    return None


def _post_message(app: Any, message: Any) -> Any:
    try:
        post_message = app.post_message
    except AttributeError:
        return None
    if callable(post_message):
        return post_message(message)
    return None


def _read_personal_context_service(app: Any) -> Any:
    getter = getattr(app, "get_personal_context_service", None)
    return getter() if callable(getter) else None


def _app_cannot_answer(app: Any) -> bool:
    """ADR-314: a never-run or exited App shows no card and takes no answer.

    A host without ``is_running`` is live; disposal settles later exits.
    """
    try:
        return not app.is_running
    except AttributeError:
        return False


def _has_served_relay_publisher(app: Any) -> bool:
    """Whether ``app`` carries a served relay publisher."""
    from tldw_chatbook.app_services import read_served_relay_publisher

    return read_served_relay_publisher(app) is not None


def _set_console_attention(app: Any, pending: int) -> None:
    """UI THREAD: remember ``pending`` on the app and repaint mounted chrome."""
    # Literal matches tldw_chatbook.Constants.CONSOLE_ATTENTION_ATTR.
    try:
        app._console_pending_interrupts = int(pending)
    except (AttributeError, TypeError):
        pass
    try:
        stack = app.screen_stack
    except (AttributeError, KeyError):
        return
    if not isinstance(stack, (list, tuple)):
        return
    try:
        needs_attention = bool(app.console_needs_attention)
    except Exception:  # noqa: BLE001 - best-effort UI attention projection
        needs_attention = False
    for screen in tuple(stack):
        sync = getattr(screen, "sync_console_attention", None)
        if callable(sync):
            try:
                sync(needs_attention)
            except Exception:  # noqa: BLE001 - isolate tearing-down screens
                pass
        query = getattr(screen, "query", None)
        if callable(query):
            try:
                bars = tuple(query("MainNavigationBar"))
            except Exception:  # noqa: BLE001 - isolate tearing-down screens
                bars = ()
            for bar in bars:
                apply_fn = getattr(bar, "apply_console_attention", None)
                if callable(apply_fn):
                    try:
                        apply_fn()
                    except Exception:  # noqa: BLE001 - isolate tearing-down nav bars
                        pass


def _ring_bell(app: Any) -> None:
    """UI THREAD: ring the host terminal bell when available."""
    bell = getattr(app, "bell", None)
    if callable(bell):
        bell()


def _read_current_screen(app: Any) -> Any:
    """UI THREAD: return the host app's active screen."""
    return app.screen


async def _push_screen(app: Any, screen: Any) -> Any:
    """UI THREAD: push a modal screen onto the host app."""
    return await app.push_screen(screen)


def _fleet_mark(action: str, app: Any, conversation_id: str) -> bool:
    """Set or clear one conversation's durable unseen-completion mark."""
    from . import console_fleet_attention as attention

    if action == "set":
        return attention.set_fleet_unseen_completion(app, conversation_id)
    return attention.clear_fleet_unseen_completion(app, conversation_id)


async def _send_refusal(app: Any, conversation_id: str | None) -> str | None:
    """Reconcile archive state before a send (``conversation_send_refusal``)."""
    from .conversation_archive_actions import conversation_send_refusal

    return await conversation_send_refusal(app, conversation_id)


async def _publish_cold_skill_trust(app: Any) -> None:
    """Ensure the app's skill trust service is built before a sync capture."""
    from .console_configuration_preparation import publish_cold_skill_trust

    await publish_cold_skill_trust(app)


async def _capture_turn_configuration(
    app: Any, controller: Any, session_id: str, **kwargs: Any
) -> Any:
    """Run the app-anchored configuration capture for ``controller``."""
    from .console_configuration_preparation import (
        _controller_capture_turn_configuration_snapshot,
    )

    return await _controller_capture_turn_configuration_snapshot(
        controller, session_id, _app=app, **kwargs
    )


def _remember_pending_mcp_capture(
    app: Any, controller: Any, session: Any, configuration: Any
) -> None:
    """Retain the pending MCP capture source for a standalone controller."""
    from .console_configuration_preparation import remember_pending_mcp_capture

    remember_pending_mcp_capture(controller, session, configuration, app=app)


def _capture_run_tool_read(
    app: Any,
    controller: Any,
    session_id: str,
    turn_context: Any,
    project_guard: Any,
    *,
    plugins: bool,
) -> Any:
    """Capture the run-start tool kill-switch read."""
    from .console_run_start_tools import capture_run_tool_read

    return capture_run_tool_read(
        controller,
        session_id,
        turn_context,
        project_guard,
        plugins=plugins,
        app=app,
    )


async def _preflight_tool_surface(
    app: Any, controller: Any, resolution: Any, **kwargs: Any
) -> Any:
    """Run preflight tool-surface composition with the host app."""
    from .console_tool_surface_preview import owned_preflight_tool_surface

    return await owned_preflight_tool_surface(
        controller, resolution, app=app, **kwargs
    )


def _project_index_service(app: Any) -> Any:
    """The app's project index service, built once off the UI thread."""
    from tldw_chatbook.Workspaces.project_index.runtime import get_project_index_service

    return get_project_index_service(app)


def _project_index_key(
    app: Any, workspace_id: str, binding_id: str, root: Any
) -> Any:
    """Derive one binding's project-index key over the host app."""
    from tldw_chatbook.Workspaces.project_index.runtime import project_index_key

    return project_index_key(app, workspace_id, binding_id, root)


def _publish_mcp_inspector_counts(
    app: Any,
    session_id: str | None,
    builtin_count: Any,
    tool_count: int | None,
    not_connected_count: int | None,
) -> None:
    """Publish one run's catalog counts where the inspector's MCP row reads them."""
    try:
        counts = app.console_selected_tool_counts
    except AttributeError:
        counts = {}
    counts.pop(session_id, None)
    app.console_tool_count = builtin_count
    app.console_mcp_tool_count = tool_count
    app.console_mcp_not_connected_count = not_connected_count


def _publish_selected_tool_count(app: Any, session_id: str, count: int) -> None:
    """Publish the selected first request's tool count for the inspector."""
    try:
        counts = app.console_selected_tool_counts
    except AttributeError:
        counts = {}
    counts[session_id] = count
    app.console_selected_tool_counts = counts


#: The host of a controller built without one: every bridge is a no-op.
NO_HOST = ConsoleControllerHost()
