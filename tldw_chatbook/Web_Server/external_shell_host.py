"""Presentation-layer wiring between ``TldwCli`` and the external Ratatui shell (ADR-385).

Lives in Rank 3 (``Web_Server/``, presentation layer per ``Docs/Architecture/layer-map.md``)
so it can legally compose ``Chat/console_shell_host.py`` (domain), ``Web_Server/``
(served relay publisher & served control handlers), and ``UI/Navigation/main_navigation.py``
(``NavigateToScreen``) with zero upward layer-direction imports.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import math
from collections.abc import Awaitable, Callable, Mapping, MutableMapping
from typing import Any

from tldw_chatbook import config as _tldw_config
from tldw_chatbook.Canvas.control_protocol import ControlMessage, ControlProtocolError
from tldw_chatbook.Chat.console_chat_models import (
    CONSOLE_GLOBAL_WORKSPACE_ID,
    ConsoleWorkspaceContext,
)
from tldw_chatbook.Chat.console_image_edit_operations import ImageEditOperationRegistry
from tldw_chatbook.Chat.console_offscreen_reconciler import (
    ConsoleOffscreenPollDriver,
    console_offscreen_reconciler_for_app,
    filter_h3_attachment_from_app_stash,
)
from tldw_chatbook.Chat.console_roleplay_identity import normalize_chat_display_name
from tldw_chatbook.Chat.console_session_settings import blank_console_session_settings
from tldw_chatbook.Chat.console_shell_host import (
    _ENV_FLIPPED_ROUTES,
    _MISSING,
    ConsoleShellRouteGuard,
    _canonicalize_route,
)
from tldw_chatbook.Logs.shell_host_bridge import (
    LogsShellHostBridge,
    suspend_textual_host_for_shell,
)
from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
from tldw_chatbook.UI.Navigation.pending_handoff_store import HandoffChannel
from tldw_chatbook.Web_Server import served_console_app
from tldw_chatbook.Web_Server.served_relay_publisher import ServedRelayPublisher
from tldw_chatbook.Workspaces import DEFAULT_WORKSPACE_ID

_CONSOLE_LIVE_CONFIG_MARKER_SECTIONS: tuple[str, ...] = ("general", "logging")


def _config_snapshot_is_disk_loaded(app_config: Any) -> bool:
    """Return ``True`` when ``app_config`` looks like a disk-loaded ``load_settings()`` map."""
    if not isinstance(app_config, Mapping):
        return False
    return all(
        section in app_config for section in _CONSOLE_LIVE_CONFIG_MARKER_SECTIONS
    )


def _is_console_app_config_cold(app: Any) -> bool:
    """Return ``True`` when a disk-loaded ``app.app_config`` needs an off-loop cache warm-up."""
    app_config = getattr(app, "app_config", None)
    if not _config_snapshot_is_disk_loaded(app_config):
        return False
    return _tldw_config._warm_config_cache_hit() is None or (
        _tldw_config._settings_cache_hit(_tldw_config._get_effective_config_path())
        is None
    )


def _read_warm_console_app_config(app: Any) -> Mapping[str, Any] | None:
    """Return the freshest Console config mapping without blocking on rebuild locks.

    Test doubles with explicit in-memory ``app_config`` dicts (not disk-loaded)
    are returned directly. Disk-loaded apps serve from ``load_settings()`` only
    when both config locks are free and both caches are already warm, deferring
    cold reloads to off-loop warm-up so the asyncio loop never stalls.
    """
    app_config = getattr(app, "app_config", None)
    if not isinstance(app_config, Mapping):
        return None
    if not _config_snapshot_is_disk_loaded(app_config):
        return app_config
    with contextlib.ExitStack() as held:
        for lock in (
            _tldw_config._settings_rebuild_lock(),
            _tldw_config._config_file_lock(),
        ):
            if not lock.acquire(blocking=False):
                return None
            held.callback(lock.release)
        if _tldw_config._warm_config_cache_hit() is None or (
            _tldw_config._settings_cache_hit(_tldw_config._get_effective_config_path())
            is None
        ):
            return None
        try:
            fresh = _tldw_config.load_settings()
        except Exception:  # noqa: BLE001 - defer instead of regressing to stale snapshot
            return None
        if isinstance(fresh, Mapping) and fresh:
            return fresh
        return None


def _read_console_default_generation(app: Any) -> int:
    """Read the app-owned explicit new-chat default generation."""
    generation = getattr(app, "console_new_chat_default_generation", 0)
    return generation if type(generation) is int and generation >= 0 else 0


def _is_console_ordered_resume_pending(app: Any) -> bool:
    """Return ``True`` while an ordered saved-conversation resume owns startup scope."""
    if getattr(app, "pending_console_resume_conversation_id", None) is not None:
        return True
    pending_handoffs = getattr(app, "pending_handoffs", None)
    has_pending = getattr(pending_handoffs, "has_pending", None)
    if callable(has_pending):
        try:
            if bool(has_pending(HandoffChannel.CONSOLE_CONVERSATION_RESUME)):
                return True
        except Exception:  # noqa: BLE001 - fail safe to preserve resume scope
            return True
    try:
        stack = getattr(app, "screen_stack", None)
        if stack is not None:
            for screen in tuple(stack):
                probe = getattr(screen, "_console_ordered_resume_pending", None)
                if callable(probe) and bool(probe()):
                    return True
    except Exception:  # noqa: BLE001 - fail safe to preserve resume scope
        return True
    return False


def _read_app_global_user_name(app: Any) -> str:
    """Return the normalized global chat display name without touching disk."""
    app_config = _read_warm_console_app_config(app)
    if not isinstance(app_config, Mapping):
        raw_cfg = getattr(app, "app_config", None)
        app_config = raw_cfg if isinstance(raw_cfg, Mapping) else {}
    chat_defaults = app_config.get("chat_defaults")
    raw_value = (
        chat_defaults.get("user_display_name", "User")
        if isinstance(chat_defaults, Mapping)
        else "User"
    )
    try:
        return (
            normalize_chat_display_name(raw_value, blank_means_none=False) or "User"
        )
    except Exception:  # noqa: BLE001
        return "User"


class _AppWorkspaceContextReader:
    """Read-only, generation-memoized Console workspace context resolver for ``app``."""

    def __init__(self, app: Any) -> None:
        self._app = app
        self._memo: tuple[Any, int, str] | None = None

    def read(self) -> ConsoleWorkspaceContext:
        registry_service = getattr(self._app, "workspace_registry_service", None)
        if registry_service is None:
            return ConsoleWorkspaceContext(
                active_workspace_id=CONSOLE_GLOBAL_WORKSPACE_ID
            )
        generation = getattr(registry_service, "mutation_generation", None)
        if isinstance(generation, bool) or not isinstance(generation, int):
            generation = None
        if (
            self._memo is not None
            and generation is not None
            and self._memo[0] is registry_service
            and self._memo[1] == generation
        ):
            return ConsoleWorkspaceContext(active_workspace_id=self._memo[2])

        workspace_id = CONSOLE_GLOBAL_WORKSPACE_ID
        try:
            get_active = getattr(registry_service, "get_active_workspace", None)
            if callable(get_active):
                active = get_active()
                if active is None:
                    workspace_id = DEFAULT_WORKSPACE_ID
                else:
                    candidate = getattr(active, "workspace_id", None)
                    if candidate:
                        workspace_id = str(candidate)
            else:
                ensure_default = getattr(
                    registry_service, "ensure_default_workspace", None
                )
                if callable(ensure_default):
                    active = ensure_default()
                    candidate = getattr(active, "workspace_id", None)
                    if candidate:
                        workspace_id = str(candidate)
        except Exception:  # noqa: BLE001 - fall back to global workspace on registry error
            return ConsoleWorkspaceContext(
                active_workspace_id=CONSOLE_GLOBAL_WORKSPACE_ID
            )

        if generation is not None:
            self._memo = (registry_service, generation, workspace_id)
        return ConsoleWorkspaceContext(active_workspace_id=workspace_id)


class AppConsoleShellBridge:
    """Opt-in unified host adapter exposing ``logs.*`` + ``console.*`` from a real app.

    Attaches to ``app.console_runtime``, ``logs_service``, and an optional
    ``LogsBufferHandler`` over one :class:`LogsShellHostBridge` +
    :class:`ServedRelayPublisher` while enforcing :class:`ConsoleShellRouteGuard`
    (ADR-385 Rule 5) and single control-channel ownership (ADR-385 Rule 8).
    """

    def __init__(
        self,
        app: Any,
        bridge: LogsShellHostBridge,
        route_guard: ConsoleShellRouteGuard,
        *,
        buffer_handler: Any = None,
        poll_interval: float = 0.5,
    ) -> None:
        if isinstance(poll_interval, bool) or not isinstance(poll_interval, (int, float)):
            raise ValueError("poll_interval must be a positive finite number")
        if not math.isfinite(poll_interval) or poll_interval <= 0:
            raise ValueError("poll_interval must be a positive finite number")

        self._app = app
        self._bridge = bridge
        self._route_guard = route_guard
        self._buffer_handler = buffer_handler
        self._publisher = ServedRelayPublisher(
            bridge.client, poll_interval=float(poll_interval)
        )
        self._offscreen_reconciler = console_offscreen_reconciler_for_app(app)

        def _read_runtime() -> Any:
            return getattr(self._app, "console_runtime", None)

        def _read_store() -> Any:
            runtime = _read_runtime()
            return getattr(runtime, "chat_store", None) if runtime is not None else None

        def _read_registry() -> ImageEditOperationRegistry | None:
            reg = getattr(self._app, "console_image_edit_operations", None)
            return reg if isinstance(reg, ImageEditOperationRegistry) else None

        def _build_default_settings() -> Any:
            app_config = getattr(self._app, "app_config", None)
            if not isinstance(app_config, Mapping):
                return None
            return blank_console_session_settings(app_config)

        def _read_agent_bridge() -> Any:
            runtime = _read_runtime()
            rt_bridge = (
                getattr(runtime, "agent_bridge", None)
                if runtime is not None
                else None
            )
            if rt_bridge is not None:
                return rt_bridge
            ctrl = (
                getattr(runtime, "chat_controller", None)
                if runtime is not None
                else None
            )
            return getattr(ctrl, "_agent_bridge", None) if ctrl is not None else None

        workspace_reader = _AppWorkspaceContextReader(self._app)

        self._offscreen_poll_driver = ConsoleOffscreenPollDriver(
            route_guard=route_guard,
            reconciler=self._offscreen_reconciler,
            read_store=_read_store,
            read_registry=_read_registry,
            read_runtime=_read_runtime,
            build_default_settings=_build_default_settings,
            ordered_resume_pending=lambda: _is_console_ordered_resume_pending(
                self._app
            ),
            read_default_generation=lambda: _read_console_default_generation(
                self._app
            ),
            read_app_config=lambda: _read_warm_console_app_config(self._app),
            read_workspace_context=workspace_reader.read,
            read_agent_bridge=_read_agent_bridge,
            read_global_user_name=lambda: _read_app_global_user_name(self._app),
            is_app_config_cold=lambda: _is_console_app_config_cold(self._app),
            warm_app_config=lambda: _tldw_config.load_settings(),
            filter_attachment_stash=lambda sid, aid: filter_h3_attachment_from_app_stash(
                self._app, sid, aid
            ),
            interval_seconds=float(poll_interval),
        )
        self._started = False
        self._previous_route_guard: Any = _MISSING
        self._installed_route_guard = False

    @classmethod
    def from_environment(
        cls,
        app: Any,
        environment: Mapping[str, str],
        *,
        logs_service: Any,
        runtime_snapshot_id: str,
        buffer_handler: Any = None,
        route_guard: ConsoleShellRouteGuard | None = None,
        on_report_bug: Any = None,
        on_shutdown: Any = None,
        on_handoff: Callable[[str, str, list[str]], Awaitable[tuple[bool, str | None]]] | None = None,
        poll_interval: float = 0.5,
        scrub_environment: bool = True,
    ) -> AppConsoleShellBridge | None:
        """Build an opt-in unified shell bridge when ``CHATBOOK_CANVAS_CONTROL_*`` is set."""
        resolved_guard = (
            route_guard
            if route_guard is not None
            else ConsoleShellRouteGuard.from_environment(environment)
        )

        async def _console_handler(request: ControlMessage) -> ControlMessage:
            if not request.message_type.startswith("console."):
                raise ControlProtocolError("authority_unavailable")
            return await served_console_app._handle_served_control_request(app, request)

        bridge = LogsShellHostBridge.from_environment(
            environment,
            logs_service=logs_service,
            runtime_snapshot_id=runtime_snapshot_id,
            on_report_bug=on_report_bug,
            on_shutdown=on_shutdown,
            console_handler=_console_handler,
            on_handoff=on_handoff,
            scrub_environment=scrub_environment,
        )
        if bridge is None:
            return None
        if scrub_environment and isinstance(environment, MutableMapping):
            environment.pop(_ENV_FLIPPED_ROUTES, None)
        return cls(
            app,
            bridge,
            resolved_guard,
            buffer_handler=buffer_handler,
            poll_interval=poll_interval,
        )

    @property
    def bridge(self) -> LogsShellHostBridge:
        return self._bridge

    @property
    def route_guard(self) -> ConsoleShellRouteGuard:
        return self._route_guard

    async def return_to_shell(
        self,
        handoff_id: str,
        return_destination: str | None = None,
        *,
        late_keys: list[str] | None = None,
        reason: str | None = None,
    ) -> None:
        """Notify the parent shell that Textual released the terminal (ADR-385 Rule 3)."""
        await self._bridge.send_handoff_returned(
            handoff_id,
            return_destination,
            late_keys=late_keys,
            reason=reason,
        )

    async def start(self) -> None:
        """Authenticate against the parent shell and attach Q6 Console + Logs push publishing."""
        if self._started:
            return
        existing_control = getattr(self._app, "served_canvas_control", None)
        if existing_control is not None and existing_control is not self._bridge.client:
            raise RuntimeError(
                "served_canvas_control is already attached to another client"
            )
        try:
            await self._bridge.start()
            self._app.served_canvas_control = self._bridge.client
            if not self._installed_route_guard:
                self._previous_route_guard = getattr(
                    self._app, "_shell_route_guard", _MISSING
                )
                self._installed_route_guard = True
            self._app._shell_route_guard = self._route_guard

            if self._buffer_handler is not None:
                self._bridge.bind_buffer_handler(self._buffer_handler)

            def _projection_source() -> Any:
                runtime = getattr(self._app, "console_runtime", None)
                if runtime is None:
                    return None
                ensure = getattr(runtime, "ensure_remote_projection", None)
                if callable(ensure):
                    return ensure(self._bridge.client.host_identity)
                return getattr(runtime, "_remote_projection", None)

            self._publisher.attach(projection_source=_projection_source)
            self._offscreen_poll_driver.start()
            self._started = True
        except BaseException:
            await self.close()
            raise

    async def close(self) -> None:
        """Detach Q6 relay publishing, restore app state, release flipped routes, and close."""
        self._started = False
        try:
            try:
                await self._offscreen_poll_driver.aclose()
            finally:
                self._route_guard.release_all()
                if self._installed_route_guard:
                    self._installed_route_guard = False
                    if (
                        getattr(self._app, "_shell_route_guard", _MISSING)
                        is self._route_guard
                    ):
                        if self._previous_route_guard is _MISSING:
                            with contextlib.suppress(AttributeError):
                                delattr(self._app, "_shell_route_guard")
                        else:
                            self._app._shell_route_guard = self._previous_route_guard
                    self._previous_route_guard = _MISSING
                try:
                    await self._publisher.aclose()
                finally:
                    if (
                        getattr(self._app, "served_canvas_control", None)
                        is self._bridge.client
                    ):
                        self._app.served_canvas_control = None
        finally:
            await self._bridge.close()


def _resolve_app_logs_service(app: Any) -> Any:
    """Resolve the app-owned ``LogsViewService`` or fall back to an empty instance."""
    from tldw_chatbook.Utils.logs_service import LogsViewService

    services = getattr(app, "services", None)
    platform = getattr(services, "platform", None) if services is not None else None
    candidate = getattr(platform, "logs_service", None) if platform is not None else None
    if isinstance(candidate, LogsViewService):
        return candidate
    return LogsViewService()


class AppTerminalHandoffController:
    """Coordinates real Textual suspend/resume handoff with ``tldw-shell`` (ADR-385 Rule 3).

    Holds Textual inside :func:`suspend_textual_host_for_shell` whenever the
    external Ratatui shell owns the terminal, resumes Textual + navigates via
    ``handle_screen_navigation(NavigateToScreen(destination))`` on
    ``shell.handoff.request``, and re-enters ``suspend_textual_host_for_shell``
    *before* emitting ``shell.handoff.returned`` when the user navigates back
    to a shell-owned route.
    """

    def __init__(
        self,
        app: Any,
        route_guard: ConsoleShellRouteGuard,
    ) -> None:
        self._app = app
        self._route_guard = route_guard
        self._adapter: AppConsoleShellBridge | None = None
        self._hold_task: asyncio.Task[None] | None = None
        self._show_requested = asyncio.Event()
        self._return_requested = asyncio.Event()
        self._hidden_ready = asyncio.Event()
        self._shown_ready = asyncio.Event()
        self._active_handoff_id: str | None = None
        self._is_shown = False
        self._closed = False
        self._hold_error: BaseException | None = None

    @staticmethod
    def can_support_handoff(app: Any) -> bool:
        """Return ``True`` only when ``app`` has real suspend + navigation support."""
        driver = getattr(app, "_driver", None)
        if driver is not None and not getattr(driver, "can_suspend", True):
            return False
        if callable(getattr(app, "_enter_shell_handoff", None)):
            return True
        return (
            callable(getattr(app, "suspend", None))
            and callable(getattr(app, "batch_update", None))
            and callable(getattr(app, "handle_screen_navigation", None))
        )

    @property
    def is_shown(self) -> bool:
        return self._is_shown

    @property
    def active_handoff_id(self) -> str | None:
        return self._active_handoff_id

    def attach_adapter(self, adapter: AppConsoleShellBridge) -> None:
        self._adapter = adapter

    async def start_hidden_hold(self) -> None:
        """Enter ``suspend_textual_host_for_shell`` and wait until Textual is suspended."""
        if self._hold_task is not None or self._closed:
            return
        self._hidden_ready.clear()
        self._hold_error = None
        self._hold_task = asyncio.create_task(
            self._hold_loop(), name="external-shell-hidden-hold"
        )
        await self._hidden_ready.wait()
        if self._hold_error is not None:
            err = self._hold_error
            self._hold_error = None
            raise err

    async def _hold_loop(self) -> None:
        try:
            while not self._closed:
                self._show_requested.clear()
                async with suspend_textual_host_for_shell(self._app):
                    self._is_shown = False
                    self._hidden_ready.set()
                    await self._show_requested.wait()
                    if self._closed:
                        return
                # Textual has resumed application mode after exiting suspend_textual_host_for_shell.
                self._is_shown = True
                self._return_requested.clear()
                self._shown_ready.set()
                await self._return_requested.wait()
                self._shown_ready.clear()
                self._hidden_ready.clear()
        except asyncio.CancelledError:
            self._is_shown = False
            raise
        except BaseException as exc:  # noqa: BLE001
            self._is_shown = False
            self._hold_error = exc
            self._hidden_ready.set()
            self._shown_ready.set()

    async def handle_handoff(
        self,
        handoff_id: str,
        destination: str,
        late_keys: list[str],
    ) -> tuple[bool, str | None]:
        """Accept ``shell.handoff.request``, resume Textual, and navigate to ``destination``."""
        driver = getattr(self._app, "_driver", None)
        if driver is not None and not getattr(driver, "can_suspend", True):
            return False, "driver_cannot_suspend"
        if self._route_guard.owns_route(destination):
            return False, "already_owned_by_shell"
        if self._active_handoff_id is not None or self._is_shown:
            return False, "handoff_already_active"

        custom_hook = getattr(self._app, "_enter_shell_handoff", None)
        if callable(custom_hook):
            outcome = custom_hook(handoff_id, destination, late_keys)
            if inspect.isawaitable(outcome):
                outcome = await outcome
            if isinstance(outcome, tuple) and len(outcome) == 2:
                accepted = bool(outcome[0])
                reason = outcome[1] if isinstance(outcome[1], str) else None
                if accepted:
                    self._active_handoff_id = handoff_id
                    self._is_shown = True
                return accepted, reason
            accepted = bool(outcome)
            if accepted:
                self._active_handoff_id = handoff_id
                self._is_shown = True
            return accepted, None

        if self._hold_task is None or self._hold_task.done():
            return False, "handoff_unavailable"

        nav = getattr(self._app, "handle_screen_navigation", None)
        if not callable(nav):
            return False, "handoff_unavailable"

        self._active_handoff_id = handoff_id
        self._shown_ready.clear()
        self._show_requested.set()
        try:
            await self._shown_ready.wait()
            if self._hold_error is not None or not self._is_shown:
                self._active_handoff_id = None
                return False, "handoff_resume_failed"

            result = nav(NavigateToScreen(destination))
            if inspect.isawaitable(result):
                await result
        except asyncio.CancelledError:
            self._active_handoff_id = None
            if self._is_shown and self._hold_task is not None and not self._hold_task.done():
                self._return_requested.set()
            raise
        except Exception:  # noqa: BLE001 -- re-suspend Textual if navigation fails
            self._active_handoff_id = None
            self._hidden_ready.clear()
            self._return_requested.set()
            await self._hidden_ready.wait()
            if self._hold_error is not None:
                err = self._hold_error
                self._hold_error = None
                # Textual failed to re-suspend: close control channel so parent shell
                # exits fail-closed instead of reclaiming stdin alongside Textual.
                if self._adapter is not None:
                    await self._adapter.close()
                raise RuntimeError(
                    "failed to re-suspend Textual after navigation failure"
                ) from err
            return False, "navigation_failed"
        return True, None

    async def return_to_shell(
        self,
        return_destination: str | None = None,
        *,
        late_keys: list[str] | None = None,
        reason: str | None = None,
    ) -> bool:
        """Re-suspend Textual FIRST (ADR-385 Rule 3), then emit ``shell.handoff.returned``."""
        handoff_id = self._active_handoff_id
        if handoff_id is None or not self._is_shown:
            return False
        self._active_handoff_id = None
        if self._hold_task is not None and not self._hold_task.done():
            self._hidden_ready.clear()
            self._return_requested.set()
            await self._hidden_ready.wait()
            if self._hold_error is not None:
                err = self._hold_error
                self._hold_error = None
                # Do NOT emit shell.handoff.returned while Textual failed to release terminal.
                if self._adapter is not None:
                    await self._adapter.close()
                raise RuntimeError(
                    "failed to re-suspend Textual before returning to shell"
                ) from err
        else:
            self._is_shown = False

        if self._adapter is not None:
            await self._adapter.return_to_shell(
                handoff_id,
                return_destination,
                late_keys=late_keys,
                reason=reason,
            )
        return True

    async def maybe_return_for_navigation(self, screen_name: str) -> bool:
        """Intercept Textual navigation to a shell-owned route during an active handoff."""
        if not self._is_shown or self._active_handoff_id is None:
            return False
        if not self._route_guard.owns_route(screen_name):
            return False
        canonical = _canonicalize_route(screen_name)
        return_dest = "console" if canonical == "chat" else canonical
        return await self.return_to_shell(
            return_dest, reason="user_switched_destination"
        )

    async def aclose(self) -> None:
        self._closed = True
        self._active_handoff_id = None
        self._show_requested.set()
        self._return_requested.set()
        task = self._hold_task
        self._hold_task = None
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self._is_shown = False


def start_external_shell_host(
    app: Any,
    *,
    after_refresh: bool = False,
) -> bool:
    """Start the opt-in ``AppConsoleShellBridge`` captured during ``TldwCli.__init__``."""
    launch_env = getattr(app, "_external_shell_launch_env", None)
    if not isinstance(launch_env, Mapping):
        return False
    # Consume and clear the captured launch dict immediately so secrets never linger.
    app._external_shell_launch_env = None
    if getattr(app, "_external_shell_start_task", None) is not None:
        return True

    from tldw_chatbook.Canvas.profiles import (
        load_application_profile_snapshot,
        runtime_snapshot_id,
    )

    existing_guard = getattr(app, "_shell_route_guard", None)
    route_guard = (
        existing_guard
        if isinstance(existing_guard, ConsoleShellRouteGuard)
        else ConsoleShellRouteGuard.from_environment(launch_env)
    )

    def _on_shutdown() -> None:
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(
                served_console_app._retire_after_control_loss(app),
                name="external-shell-shutdown",
            )
        except RuntimeError:
            exit_fn = getattr(app, "exit", None)
            if callable(exit_fn):
                exit_fn()

    handoff_controller: AppTerminalHandoffController | None = None
    on_handoff: Callable[[str, str, list[str]], Awaitable[tuple[bool, str | None]]] | None = None
    if AppTerminalHandoffController.can_support_handoff(app):
        handoff_controller = AppTerminalHandoffController(app, route_guard)
        on_handoff = handoff_controller.handle_handoff

    adapter: AppConsoleShellBridge | None = None
    try:
        snapshot = getattr(app, "_canvas_profile_snapshot", None)
        if snapshot is None:
            snapshot = load_application_profile_snapshot()
            app._canvas_profile_snapshot = snapshot
        snap_id = runtime_snapshot_id(snapshot)

        adapter = AppConsoleShellBridge.from_environment(
            app,
            dict(launch_env),
            logs_service=_resolve_app_logs_service(app),
            runtime_snapshot_id=snap_id,
            buffer_handler=getattr(app, "_persistent_log_handler", None),
            route_guard=route_guard,
            on_shutdown=_on_shutdown,
            on_handoff=on_handoff,
            scrub_environment=True,
        )
    except (ControlProtocolError, ValueError, RuntimeError, OSError):
        adapter = None

    if adapter is None:
        app._external_shell_handoff = None
        app._external_shell_lifetime_task = asyncio.create_task(
            served_console_app._retire_after_control_loss(app),
            name="external-shell-unavailable",
        )
        return True

    app._external_shell_bridge = adapter
    if handoff_controller is not None:
        handoff_controller.attach_adapter(adapter)
        app._external_shell_handoff = handoff_controller
    else:
        app._external_shell_handoff = None

    async def _run_start() -> None:
        if after_refresh:
            refreshed: asyncio.Future[BaseException | None] = (
                asyncio.get_running_loop().create_future()
            )

            def _done(error: BaseException | None = None) -> None:
                if not refreshed.done():
                    refreshed.set_result(error)

            def _register() -> None:
                if refreshed.done():
                    return
                try:
                    screen = getattr(app, "screen", None)
                    if screen is None or not screen.call_after_refresh(_done):
                        _done(None)
                except Exception as err:  # noqa: BLE001
                    _done(err)

            call_next = getattr(app, "call_next", None)
            if callable(call_next):
                call_next(_register)
                error = await refreshed
                if error is not None:
                    raise error
        if getattr(app, "_shutting_down", False) or getattr(app, "_exit", False):
            raise asyncio.CancelledError
        if (
            handoff_controller is not None
            and not callable(getattr(app, "_enter_shell_handoff", None))
        ):
            await handoff_controller.start_hidden_hold()
        await adapter.start()

    task = asyncio.create_task(_run_start(), name="start_external_shell_host")
    app._external_shell_start_task = task

    async def _watch_shell() -> None:
        await adapter.bridge.wait_until_done()
        if (
            getattr(app, "_external_shell_bridge", None) is adapter
            and not getattr(app, "_shutting_down", False)
            and not getattr(app, "_exit", False)
        ):
            await served_console_app._retire_after_control_loss(app)

    def _observe(completed: asyncio.Task[None]) -> None:
        if (
            getattr(app, "_external_shell_bridge", None) is not adapter
            or getattr(app, "_shutting_down", False)
            or getattr(app, "_exit", False)
        ):
            return
        try:
            completed.result()
            app._external_shell_lifetime_task = asyncio.create_task(
                _watch_shell(),
                name="external-shell-lifetime",
            )
        except asyncio.CancelledError:
            pass
        except Exception:  # noqa: BLE001 -- fail-closed retirement on shell attach failure
            app._external_shell_lifetime_task = asyncio.create_task(
                served_console_app._retire_after_control_loss(app),
                name="external-shell-refused",
            )

    task.add_done_callback(_observe)
    return True


async def stop_external_shell_host(app: Any) -> None:
    """Cancel external shell background tasks, release hidden hold, and close bridge."""
    app._external_shell_launch_env = None
    lifetime = getattr(app, "_external_shell_lifetime_task", None)
    app._external_shell_lifetime_task = None
    if lifetime is not None and not lifetime.done():
        lifetime.cancel()
        await asyncio.gather(lifetime, return_exceptions=True)
    start_task = getattr(app, "_external_shell_start_task", None)
    app._external_shell_start_task = None
    if start_task is not None and not start_task.done():
        start_task.cancel()
        await asyncio.gather(start_task, return_exceptions=True)
    handoff = getattr(app, "_external_shell_handoff", None)
    app._external_shell_handoff = None
    try:
        if handoff is not None:
            await handoff.aclose()
    finally:
        adapter = getattr(app, "_external_shell_bridge", None)
        app._external_shell_bridge = None
        if adapter is not None:
            await adapter.close()
