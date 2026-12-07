"""Console audio notification runtime orchestration and interrupt hooks (ADR-375).

Extracted from ``console_runtime.py``, ``console_chat_controller.py``, and
``console_interrupt_rounds.py`` to keep those modules within their architecture
size budgets while keeping ``Utils/audio_notifications.py`` completely unimported
at boot and whenever ``[console.audio_notifications] enabled`` is ``False``.

This is a Rank 2 domain module: it must never import ``UI``, ``Widgets``, or
``Event_Handlers``.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import sys
from collections.abc import Callable, Mapping
from threading import get_ident
from typing import Any

from loguru import logger

from tldw_chatbook.Chat.console_chat_models import (
    CONSOLE_PENDING_HOOK_REVIEW_KIND,
    CONSOLE_PENDING_QUESTION_KIND,
    ConsoleRunMarker,
    ConsoleRunStatus,
)
from tldw_chatbook.Utils.Utils import coerce_bool_flag

_TERMINAL_PRIOR_STATUSES = frozenset(
    {
        ConsoleRunStatus.BLOCKED,
        ConsoleRunStatus.COMPLETED,
        ConsoleRunStatus.FAILED,
        ConsoleRunStatus.STOPPED,
    }
)


def _target_is_headless(target: Any) -> bool:
    if target is None:
        return False
    try:
        return bool(target.is_headless)
    except AttributeError:
        return False


def _target_has_focus(target: Any) -> bool:
    if target is None:
        return True
    try:
        return target.app_focus is not False
    except AttributeError:
        return True


def _target_bell(target: Any) -> Callable[[], None] | None:
    if target is None:
        return None
    try:
        bell = target.bell
    except AttributeError:
        return None
    return bell if callable(bell) else None


def _target_call_from_thread(target: Any) -> Callable[..., Any] | None:
    if target is None:
        return None
    try:
        fn = target.call_from_thread
    except AttributeError:
        return None
    return fn if callable(fn) else None


def _target_thread_id(target: Any) -> int | None:
    if target is None:
        return None
    try:
        tid = target._thread_id
    except AttributeError:
        return None
    return tid if isinstance(tid, int) else None


def _round_state_live(state: Mapping[str, Any] | None) -> bool:
    """Return whether an interrupt/hook/chat-create round is still unsettled."""
    if state is None or bool(state.get("revoked")) or bool(state.get("settled")):
        return False
    event = state.get("event")
    is_set = getattr(event, "is_set", None)
    return not (callable(is_set) and bool(is_set()))


def audio_notifications_enabled_fast(
    *,
    reader: Callable[..., Any] | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[bool, object]:
    """Cheap pre-check for ``[console.audio_notifications] enabled``.

    Avoids importing ``tldw_chatbook.Utils.audio_notifications`` on the default
    disabled path (ADR-097 / ADR-375).

    Args:
        reader: Optional ``get_cli_setting`` callable (e.g., from
            ``InterruptRoundHost.read_global_get_cli_setting()``).
        env: Optional environment mapping (defaults to ``os.environ``).

    Returns:
        ``(enabled, raw_config_value)``.
    """
    import tldw_chatbook.config as _config_mod

    source_env = os.environ if env is None else env
    raw_env = source_env.get("TLDW_CONSOLE_AUDIO_NOTIFICATIONS")
    if isinstance(raw_env, str):
        stripped = raw_env.strip()
        if stripped:
            if not coerce_bool_flag(stripped, False):
                return (False, None)
            cfg_reader = _resolve_cli_setting_reader(reader, _config_mod)
            try:
                return (True, cfg_reader("console", "audio_notifications", None))
            except Exception:  # noqa: BLE001 -- fail-safe config read
                return (True, None)

    cfg_reader = _resolve_cli_setting_reader(reader, _config_mod)
    try:
        raw_cfg = cfg_reader("console", "audio_notifications", None)
    except Exception:  # noqa: BLE001 -- opt-in feature fails closed on config error
        return (False, None)
    if isinstance(raw_cfg, Mapping):
        return (coerce_bool_flag(raw_cfg.get("enabled"), False), raw_cfg)
    return (False, raw_cfg)


def _resolve_cli_setting_reader(
    reader: Callable[..., Any] | None, config_mod: Any
) -> Callable[..., Any]:
    """Follow patched ``config.get_cli_setting`` unless caller patched its own."""
    if reader is None:
        return config_mod.get_cli_setting
    if (
        getattr(reader, "__module__", "") == "tldw_chatbook.config"
        and config_mod.get_cli_setting is not reader
    ):
        return config_mod.get_cli_setting
    return reader


def is_console_audio_busy(runtime: Any) -> bool:
    """Return whether TTS playback, dictation, or realtime voice is active.

    Inspects already-loaded modules via ``sys.modules`` and runtime view state
    only — never imports ``sounddevice``, ``TTS.audio_player``, or
    ``Audio.streaming_sink``, and never instantiates audio singletons (ADR-375).

    Args:
        runtime: The ``ConsoleRuntime`` instance (or compatible view holder).

    Returns:
        ``True`` if Console speech/audio output or capture is currently active.
    """
    modules = sys.modules

    audio_player_mod = modules.get("tldw_chatbook.TTS.audio_player")
    if audio_player_mod is not None:
        player = getattr(audio_player_mod, "_audio_player_instance", None)
        is_playing = getattr(player, "is_playing", None) if player is not None else None
        if callable(is_playing):
            try:
                if bool(is_playing()):
                    return True
            except Exception:  # noqa: BLE001 -- broken player must not crash check
                pass

    sink_mod = modules.get("tldw_chatbook.Audio.streaming_sink")
    if sink_mod is not None:
        sink_lock = getattr(sink_mod, "_LIVE_SINK_LOCK", None)
        try:
            if sink_lock is not None:
                with sink_lock:
                    live_sink = getattr(sink_mod, "_LIVE_SINK", None)
            else:
                live_sink = getattr(sink_mod, "_LIVE_SINK", None)
            if live_sink is not None:
                return True
        except Exception:  # noqa: BLE001 -- defensive check on sink module
            pass

    view = getattr(runtime, "view", None)
    if view is not None:
        try:
            if getattr(view, "_console_dictation_state", "idle") != "idle":
                return True
        except Exception:  # noqa: BLE001 -- partial/detached view
            pass
        try:
            if getattr(view, "_console_realtime", None) is not None:
                return True
        except Exception:  # noqa: BLE001 -- partial/detached view
            pass

    return False


def ensure_audio_notification_dispatcher(runtime: Any) -> Any:
    """Lazily construct and return the runtime-owned audio notification dispatcher."""
    dispatcher = runtime._audio_notification_dispatcher
    if dispatcher is not None:
        return dispatcher
    with runtime._audio_notification_lock:
        dispatcher = runtime._audio_notification_dispatcher
        if dispatcher is None:
            from tldw_chatbook.Utils.audio_notifications import (
                ConsoleAudioNotificationDispatcher,
            )

            dispatcher = ConsoleAudioNotificationDispatcher()
            runtime._audio_notification_dispatcher = dispatcher
    return dispatcher


def shutdown_audio_notification_dispatcher(runtime: Any) -> None:
    """Shut down ``runtime``'s audio notification dispatcher if built."""
    dispatcher = getattr(runtime, "_audio_notification_dispatcher", None)
    if dispatcher is None:
        return
    try:
        dispatcher.shutdown()
    except Exception:  # noqa: BLE001 -- shutdown must not block teardown
        logger.debug("Audio notification dispatcher shutdown failed")


def build_audio_bell_callback(runtime: Any) -> Callable[[], None] | None:
    """Return a UI-thread-safe terminal bell callback guarded against disposal."""
    app_obj = getattr(runtime, "_app", None)
    bell = _target_bell(app_obj)
    if bell is None:
        return None
    call_from_thread = _target_call_from_thread(app_obj)
    try:
        ui_loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
    except RuntimeError:
        ui_loop = None

    def _safe_ui_bell() -> None:
        if getattr(runtime, "_disposed", False):
            return
        bell()

    def _ring_bell() -> None:
        if getattr(runtime, "_disposed", False):
            return
        app_thread_id = _target_thread_id(app_obj)
        ui_thread_id = (
            app_thread_id
            if app_thread_id is not None
            else getattr(runtime, "_receipt_owner_thread_id", None)
        )
        if get_ident() == ui_thread_id:
            _safe_ui_bell()
            return
        if ui_loop is not None and not ui_loop.is_closed():
            with contextlib.suppress(RuntimeError):
                ui_loop.call_soon_threadsafe(_safe_ui_bell)
            return
        if call_from_thread is not None:
            call_from_thread(bell)
        else:
            _safe_ui_bell()

    return _ring_bell


def handle_console_audio_event(
    runtime: Any, kind: str, session_id: str | None = None
) -> bool:
    """Evaluate gating rules and dispatch a Console audio notification (ADR-375).

    Args:
        runtime: Owning ``ConsoleRuntime`` instance.
        kind: Event category (``run_finished``, ``run_failed``, ``ask_user``,
            ``needs_approval``).
        session_id: Owning Console session id, if any.

    Returns:
        ``True`` when the dispatcher played or queued the notification.
    """
    app_obj = getattr(runtime, "_app", None)
    is_headless = _target_is_headless(app_obj)
    if getattr(runtime, "_disposed", False) or is_headless:
        return False
    enabled, raw_cfg = audio_notifications_enabled_fast()
    if not enabled:
        return False

    from tldw_chatbook.Utils.audio_notifications import (
        normalize_console_audio_notifications,
    )

    settings = normalize_console_audio_notifications(raw_cfg)
    if not settings.allows(kind):
        return False

    if settings.focus_policy != "always":
        controller = getattr(runtime, "_chat_controller", None)
        store = getattr(controller, "store", None) if controller is not None else None
        active_session_id = (
            getattr(store, "active_session_id", None) or ""
            if store is not None
            else ""
        )
        interrupt_host = (
            getattr(controller, "_interrupt_host", None)
            if controller is not None
            else None
        )
        is_unfocused = (
            (session_id is not None and session_id != active_session_id)
            or getattr(interrupt_host, "view_visible", None) is False
            or getattr(runtime, "view", None) is None
            or not _target_has_focus(app_obj)
        )
        if not is_unfocused:
            return False

    if settings.suppress_during_speech and is_console_audio_busy(runtime):
        return False

    try:
        dispatcher = runtime.ensure_audio_notification_dispatcher()
        result = dispatcher.notify(
            kind,
            settings=settings,
            bell_callback=build_audio_bell_callback(runtime),
            is_headless=is_headless,
        )
        return bool(getattr(result, "played", False))
    except Exception as exc:  # noqa: BLE001 -- audio notifications are best-effort
        logger.debug(
            "Console audio notification dispatch failed (kind={}, error={})",
            kind,
            type(exc).__name__,
        )
        return False


def notify_terminal_audio_event(
    notify_fn: Any,
    session_id: str,
    status: ConsoleRunStatus,
    previous_status: ConsoleRunStatus,
) -> None:
    """Best-effort dispatch of ``run_finished`` / ``run_failed`` at non-terminal -> terminal."""
    if notify_fn is None or previous_status in _TERMINAL_PRIOR_STATUSES:
        return
    if status is ConsoleRunStatus.COMPLETED:
        audio_kind = "run_finished"
    elif status is ConsoleRunStatus.FAILED:
        audio_kind = "run_failed"
    else:
        return
    try:
        notify_fn(audio_kind, session_id)
    except Exception as exc:  # noqa: BLE001 -- audio notifications are best-effort
        logger.debug(
            "Console audio notification hook failed (kind={}, error={})",
            audio_kind,
            type(exc).__name__,
        )


def publish_queue_chain_terminal(
    controller: Any,
    session_id: str,
    status: ConsoleRunStatus,
    logical_outcome_id: str | None,
) -> None:
    """Publish coalesced terminal markers, toasts, and audio cues at chain end."""
    if status not in {ConsoleRunStatus.COMPLETED, ConsoleRunStatus.FAILED}:
        return
    if not controller.activity_for(session_id).terminal_notification_eligible:
        return
    active_id = controller.store.active_session_id or ""
    if (
        session_id != active_id or controller._interrupt_host.view_visible is False
    ) and logical_outcome_id:
        controller._publish_inactive_outcome(
            session_id=session_id,
            status=status,
            logical_outcome_id=logical_outcome_id,
            assistant_message_id=controller._ordinary_outcome_assistant_ids.get(
                session_id
            ),
        )
    if session_id != active_id:
        marker = (
            ConsoleRunMarker.FINISHED_OK
            if status is ConsoleRunStatus.COMPLETED
            else ConsoleRunMarker.FINISHED_FAILED
        )
        controller._unvisited_outcomes[session_id] = marker
        if controller.notify_run_outcome is not None:
            controller.notify_run_outcome(session_id, status)
    elif status is ConsoleRunStatus.FAILED and controller.notify_run_failure is not None:
        controller.notify_run_failure(controller.run_state_for(session_id).visible_copy)
    if controller.notify_audio_event is not None:
        audio_kind = (
            "run_finished"
            if status is ConsoleRunStatus.COMPLETED
            else "run_failed"
        )
        try:
            controller.notify_audio_event(audio_kind, session_id)
        except Exception as exc:  # noqa: BLE001 -- audio notifications are best-effort
            logger.debug(
                "Console audio notification hook failed (kind={}, error={})",
                audio_kind,
                type(exc).__name__,
            )


def interrupt_bell_enabled(host: Any) -> bool:
    """Resolve ``[console] interrupt_bell``: environment, then config, then on."""
    env_value = host.read_global__bool_or_none()(
        host.read_global_os()
        .environ.get(host.read_global_INTERRUPT_BELL_ENV_VAR(), "")
        .strip()
    )
    if env_value is not None:
        return env_value
    config_value = host.read_global__bool_or_none()(
        host.read_global_get_cli_setting()("console", "interrupt_bell", None)
    )
    return True if config_value is None else config_value


def _chat_create_round_live(host: Any, round_id: str | None) -> bool:
    """Return whether a pending ``chat_create`` round is live under its lock."""
    chat_create_lock = host.read_controller__pending_chat_create_lock()
    chat_create_rounds = host.read_controller__pending_chat_create_rounds()
    if chat_create_lock is None or chat_create_rounds is None:
        return False
    with chat_create_lock:
        if round_id is None:
            return any(
                _round_state_live(state) for state in chat_create_rounds.values()
            )
        return _round_state_live(chat_create_rounds.get(round_id))


def apply_interrupt_round_audio_attention(
    host: Any,
    app: Any,
    *,
    total: int,
    kind: str,
    raised: bool,
    session_id: str | None,
    round_id: str | None,
    current: int,
) -> None:
    """Dispatch ADR-375 interrupt audio cues or legacy off-screen ``interrupt_bell``."""
    is_headless = _target_is_headless(app)
    enabled, _raw_cfg = audio_notifications_enabled_fast(
        reader=host.read_global_get_cli_setting(),
        env=host.read_global_os().environ,
    )
    chat_create_kind = host.read_global_CONSOLE_PENDING_CHAT_CREATE_KIND()
    if enabled:
        # ADR-375: suppress legacy interrupt_bell across ALL interrupt rounds
        # whenever audio_notifications is enabled.
        if raised and not is_headless:
            if round_id is None:
                round_live = current > 0 or (
                    kind == chat_create_kind and _chat_create_round_live(host, None)
                )
            else:
                with host.lock:
                    state = host.registries.get(kind, {}).get(round_id)
                    round_live = _round_state_live(state)
                if not round_live and kind == chat_create_kind:
                    round_live = _chat_create_round_live(host, round_id)
            if round_live:
                read_notify = host.read_controller_notify_audio_event
                notify_audio = read_notify() if callable(read_notify) else None
                if callable(notify_audio):
                    mapped_kind = (
                        "ask_user"
                        if kind == CONSOLE_PENDING_QUESTION_KIND
                        else "needs_approval"
                    )
                    try:
                        notify_audio(mapped_kind, session_id)
                    except Exception as exc:  # noqa: BLE001 -- audio notifications are best-effort
                        host.read_global_logger().debug(
                            "Console audio notification hook failed "
                            "(kind={}, error={})",
                            mapped_kind,
                            type(exc).__name__,
                        )
        return

    ring = (
        raised
        and total > 0
        and kind not in (chat_create_kind, CONSOLE_PENDING_HOOK_REVIEW_KIND)
        and host.read_controller__interrupt_bell_enabled()()
        and host.read_controller__approval_view_is_detached()()
        and not is_headless
    )
    bell = _target_bell(app) if ring else None
    if bell is not None:
        bell()


def schedule_hook_review_audio_attention(host: Any, state: Mapping[str, Any]) -> None:
    """Marshal a live-checked ``needs_approval`` audio check onto ``state['loop']``."""
    loop = state.get("loop")
    if loop is None:
        return
    review_id = state.get("review_id")
    session_id = state.get("session_id")

    def _apply() -> None:
        app = host.read_controller_app()
        if app is None:
            return
        with host.lock:
            live = host.registries[CONSOLE_PENDING_HOOK_REVIEW_KIND].get(review_id)
            still_live = live is state and _round_state_live(live)
        if not still_live:
            return
        current = host.pending_total()
        apply_interrupt_round_audio_attention(
            host,
            app,
            total=current,
            kind=CONSOLE_PENDING_HOOK_REVIEW_KIND,
            raised=True,
            session_id=session_id,
            round_id=review_id,
            current=current,
        )

    with contextlib.suppress(RuntimeError):
        loop.call_soon_threadsafe(_apply)
