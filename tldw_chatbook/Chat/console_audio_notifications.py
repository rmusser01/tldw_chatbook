"""Console audio notification runtime orchestration and interrupt hooks (ADR-383).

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
import sys
from collections.abc import Callable, Mapping
from threading import get_ident
from typing import Any

from loguru import logger

from tldw_chatbook.Chat.console_chat_models import (
    CONSOLE_PENDING_HOOK_REVIEW_KIND,
    CONSOLE_PENDING_QUESTION_KIND,
)
from tldw_chatbook.Chat.console_prompt_queue_coordinator import (
    console_audio_enabled_fast,
    notify_terminal_audio_event as notify_terminal_audio_event,
    publish_queue_chain_terminal as publish_queue_chain_terminal,
    target_is_headless as _target_is_headless,
)

audio_notifications_enabled_fast = console_audio_enabled_fast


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


def is_console_audio_busy(runtime: Any) -> bool:
    """Return whether TTS playback, dictation, or realtime voice is active.

    Inspects already-loaded modules via ``sys.modules`` and runtime view state
    only — never imports ``sounddevice``, ``TTS.audio_player``, or
    ``Audio.streaming_sink``, and never instantiates audio singletons (ADR-383).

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
            if getattr(runtime, "_disposed", False):
                dispatcher.shutdown()
                return dispatcher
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
            call_from_thread(_safe_ui_bell)
        else:
            _safe_ui_bell()

    return _ring_bell


def handle_console_audio_event(
    runtime: Any, kind: str, session_id: str | None = None
) -> bool:
    """Evaluate gating rules and dispatch a Console audio notification (ADR-383).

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
    target: Any,
    *,
    total: int,
    kind: str,
    raised: bool,
    session_id: str | None,
    round_id: str | None,
    current: int,
) -> None:
    """Dispatch ADR-383 interrupt audio cues or legacy off-screen ``interrupt_bell``."""
    is_headless = _target_is_headless(target)
    enabled, _raw_cfg = audio_notifications_enabled_fast(
        reader=host.read_global_get_cli_setting(),
        env=host.read_global_os().environ,
    )
    chat_create_kind = host.read_global_CONSOLE_PENDING_CHAT_CREATE_KIND()
    if enabled:
        # ADR-383: suppress legacy interrupt_bell across ALL interrupt rounds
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
    bell = _target_bell(target) if ring else None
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
        controller_host = host.read_controller_host()
        if not getattr(controller_host, "has_host", False):
            return
        with host.lock:
            live = host.registries[CONSOLE_PENDING_HOOK_REVIEW_KIND].get(review_id)
            still_live = live is state and _round_state_live(live)
        if not still_live:
            return
        current = host.pending_total()
        apply_interrupt_round_audio_attention(
            host,
            controller_host,
            total=current,
            kind=CONSOLE_PENDING_HOOK_REVIEW_KIND,
            raised=True,
            session_id=session_id,
            round_id=review_id,
            current=current,
        )

    with contextlib.suppress(RuntimeError):
        loop.call_soon_threadsafe(_apply)
