"""Host presentation visibility and local-free fatal crash guards (ADR-385 Rules 2 & 3)."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

from loguru import logger

from tldw_chatbook.app_services import (
    format_plain_traceback_without_locals,
    read_console_runtime,
)

#: Bounded queue for notifications raised while Textual presentation is hidden
#: under an external shell (ADR-385 Rule 3: notices must not time out unseen).
_MAX_HIDDEN_NOTICES = 64

#: Module-level lock solely for race-free creation of per-instance notice locks.
_HIDDEN_NOTICE_LOCK_INIT = threading.Lock()

#: Re-entrancy guard preventing a hidden-notice listener that calls notify() from
#: recursing unboundedly back into listener dispatch on the same thread.
_HIDDEN_NOTICE_DISPATCH_TLS = threading.local()


def _enqueue_hidden_notice(
    queue: deque[dict[str, Any]],
    entry: dict[str, Any],
    *,
    prepend: bool = False,
) -> int:
    """Insert ``entry`` into a bounded deque, preferring to evict non-errors first.

    Returns the number of evicted entries (0 or 1) so the host can surface an
    omitted-count summary on resume instead of dropping notices silently.
    """
    dropped = 0
    if len(queue) >= _MAX_HIDDEN_NOTICES:
        evicted = False
        for idx, existing in enumerate(queue):
            if existing.get("severity") != "error":
                del queue[idx]
                evicted = True
                break
        if not evicted:
            queue.popleft()
        dropped = 1
    if prepend:
        queue.appendleft(entry)
    else:
        queue.append(entry)
    return dropped


class HostPresentationMixin:
    """ADR-385 Rule 2 crash-exit / local-free traceback and Rule 3 hidden-host state."""

    def _hidden_notice_lock(self) -> threading.Lock:
        lock = self.__dict__.get("_hidden_notice_mutex")
        if lock is None:
            with _HIDDEN_NOTICE_LOCK_INIT:
                lock = self.__dict__.get("_hidden_notice_mutex")
                if lock is None:
                    lock = threading.Lock()
                    self.__dict__["_hidden_notice_mutex"] = lock
        return lock

    @property
    def presentation_hidden(self) -> bool:
        """Whether Textual presentation is hidden behind an external shell (ADR-385 Rule 3)."""
        return bool(self.__dict__.get("_presentation_hidden", False))

    @property
    def fatal_ui_crash(self) -> bool:
        """Whether a fatal UI crash occurred during ``_handle_exception`` or ``_fatal_error``."""
        return bool(self.__dict__.get("_fatal_ui_crash", False))

    @property
    def pending_hidden_notices(self) -> tuple[dict[str, Any], ...]:
        """Read-only thread-safe snapshot of notices queued while hidden."""
        with self._hidden_notice_lock():
            queue = self.__dict__.get("_hidden_notices")
            if not queue:
                return ()
            return tuple(dict(item) for item in queue)

    def add_hidden_notice_listener(
        self, listener: Callable[[dict[str, Any]], None]
    ) -> None:
        """Register a callback invoked when a notice arrives while hidden (ADR-385 Rule 3)."""
        with self._hidden_notice_lock():
            listeners = self.__dict__.get("_hidden_notice_listeners")
            if listeners is None:
                listeners = []
                self.__dict__["_hidden_notice_listeners"] = listeners
            if listener not in listeners:
                listeners.append(listener)

    def remove_hidden_notice_listener(
        self, listener: Callable[[dict[str, Any]], None]
    ) -> None:
        """Unregister a previously registered hidden-notice listener."""
        with self._hidden_notice_lock():
            listeners = self.__dict__.get("_hidden_notice_listeners")
            if listeners and listener in listeners:
                listeners.remove(listener)

    def _record_fatal_ui_crash(self, raised: BaseException) -> None:
        """Mark fatal crash state and emit a plain local-free traceback to the app log."""
        self.__dict__["_fatal_ui_crash"] = True
        try:
            logging.getLogger(__name__).error(
                "Fatal UI exception (plain traceback, no locals):\n%s",
                format_plain_traceback_without_locals(raised),
            )
        except Exception:  # noqa: BLE001 -- crash handler must reach super()
            pass

    def _fatal_error(self) -> None:
        """Exit after an unhandled UI exception without printing frame locals or message secrets (ADR-385 Rule 2).

        Textual's stock ``App._fatal_error`` renders Rich's ``Traceback(show_locals=True)``
        to stderr, which under the external shell is redirected into the host log on disk.
        """
        import sys

        import rich
        from rich.segment import Segments
        from rich.text import Text
        from rich.traceback import Traceback

        self.__dict__["_fatal_ui_crash"] = True
        self.bell()
        exc = sys.exc_info()[1]
        renderable: Any = (
            Text(format_plain_traceback_without_locals(exc))
            if exc is not None
            else Traceback(show_locals=False, width=None, suppress=[rich])
        )
        self._exit_renderables.append(
            Segments(self.console.render(renderable, self.console.options))
        )
        self._close_messages_no_wait()

    def _refresh_console_hidden_state(self, *, now_hidden: bool) -> None:
        """Synchronize Console clocks, hidden announcements, deferred acks, and remounts."""
        runtime = read_console_runtime(self)  # type: ignore[arg-type]
        controller = getattr(runtime, "chat_controller", None) if runtime is not None else None
        interrupt_host = (
            getattr(controller, "_interrupt_host", None) if controller is not None else None
        )
        if interrupt_host is not None:
            refresh = getattr(interrupt_host, "refresh_decision_clocks", None)
            if callable(refresh):
                try:
                    refresh()
                except Exception as exc:  # noqa: BLE001 -- visibility transition must never raise
                    logger.debug(
                        "refresh_decision_clocks failed during visibility change: {}",
                        type(exc).__name__,
                    )
            if now_hidden:
                announce = getattr(interrupt_host, "announce_hidden_decisions", None)
                if callable(announce):
                    try:
                        announce()
                    except Exception as exc:  # noqa: BLE001 -- visibility transition must never raise
                        logger.debug(
                            "announce_hidden_decisions failed during hide: {}",
                            type(exc).__name__,
                        )

        if runtime is None:
            return

        if now_hidden:
            pause_pi = getattr(runtime, "_pause_project_instruction_generation", None)
            if callable(pause_pi):
                generation = getattr(runtime, "_attached_generation", None)
                try:
                    try:
                        pause_pi(generation, clear_projection=False)
                    except TypeError:
                        pause_pi(generation)
                except Exception as exc:  # noqa: BLE001 -- hide hook must never raise
                    logger.debug(
                        "_pause_project_instruction_generation failed on hide: {}",
                        type(exc).__name__,
                    )
            self._request_console_attention_refresh(runtime)
            return

        # Showing (True -> False): acknowledge deferred receipts, clear SUBAGENT_UNSEEN
        # if a turn finished while hidden, and remount any decision raised while hidden.
        view = getattr(runtime, "view", None)
        has_answerable_fn = getattr(runtime, "has_answerable_view", None)
        view_is_answerable = (
            bool(has_answerable_fn()) if callable(has_answerable_fn) else view is not None
        )
        if view is not None:
            deferred = getattr(view, "_hidden_deferred_receipts", None)
            resync_needed = bool(getattr(view, "_hidden_receipt_resync_needed", False))
            if view_is_answerable:
                if deferred is not None:
                    view._hidden_deferred_receipts = None
                    rendered, gen = deferred
                    ack_fn = getattr(runtime, "acknowledge_rendered_terminal_receipts", None)
                    if rendered and callable(ack_fn):
                        try:
                            ack_fn(rendered, view=view, attachment_generation=gen)
                        except Exception as exc:  # noqa: BLE001 -- resume hook must never raise
                            logger.debug(
                                "acknowledge_rendered_terminal_receipts failed on show: {}",
                                type(exc).__name__,
                            )
                if resync_needed:
                    view._hidden_receipt_resync_needed = False
                start_sync = getattr(view, "_start_console_transcript_sync_timer", None)
                if callable(start_sync):
                    try:
                        start_sync()
                    except Exception as exc:  # noqa: BLE001 -- resume hook must never raise
                        logger.debug(
                            "_start_console_transcript_sync_timer failed on show: {}",
                            type(exc).__name__,
                        )
                fleet = getattr(view, "_fleet", None)
                poke_wake = getattr(fleet, "_poke_console_wake_retry", None)
                if callable(poke_wake):
                    try:
                        poke_wake()
                    except Exception as exc:  # noqa: BLE001 -- resume hook must never raise
                        logger.debug(
                            "_poke_console_wake_retry failed on show: {}",
                            type(exc).__name__,
                        )
            elif resync_needed or deferred is not None:
                # Covered by a modal on show: clear markers so on_screen_resume re-syncs.
                view._hidden_receipt_resync_needed = False
                view._hidden_deferred_receipts = None
                view._last_native_transcript_refresh_key = None
                view._console_transcript_sync_token = None

            session_module = getattr(view, "_session", None)
            schedule_read = getattr(
                session_module, "schedule_manual_read_acknowledgement", None
            )
            if callable(schedule_read):
                try:
                    schedule_read()
                except Exception as exc:  # noqa: BLE001 -- resume hook must never raise
                    logger.debug(
                        "schedule_manual_read_acknowledgement failed on show: {}",
                        type(exc).__name__,
                    )

        if view_is_answerable:
            active_session_id = getattr(
                getattr(controller, "store", None), "active_session_id", None
            )
            if active_session_id:
                mounted_map = getattr(
                    controller, "_console_answerable_decision_by_session", None
                )
                mounted_id = (
                    mounted_map.get(active_session_id)
                    if isinstance(mounted_map, dict)
                    else None
                )
                derive = getattr(controller, "pending_decision_projection", None)
                pending_proj = derive(active_session_id) if callable(derive) else None
                if pending_proj is not None:
                    if getattr(pending_proj, "decision_id", None) != mounted_id:
                        remount_approval = getattr(
                            runtime, "remount_pending_approval", None
                        )
                        if callable(remount_approval):
                            try:
                                remount_approval()
                            except Exception as exc:  # noqa: BLE001 -- resume hook must never raise
                                logger.debug(
                                    "remount_pending_approval failed on show: {}",
                                    type(exc).__name__,
                                )
                else:
                    resume_state = getattr(view, "_task_resume_state", None)
                    has_stale_card = mounted_id is not None or any(
                        getattr(resume_state, attr, None) is not None
                        for attr in (
                            "pending_approval",
                            "pending_skill_install",
                            "pending_skill_script",
                        )
                    )
                    if has_stale_card:
                        project_active = getattr(
                            controller,
                            "project_pending_decision_for_active_session",
                            None,
                        )
                        if callable(project_active):
                            try:
                                project_active()
                            except Exception as exc:  # noqa: BLE001 -- resume hook must never raise
                                logger.debug(
                                    "project_pending_decision_for_active_session failed on show: {}",
                                    type(exc).__name__,
                                )
                remount_kinds = getattr(controller, "_remount_session_kinds", None)
                if callable(remount_kinds):
                    try:
                        remount_kinds(active_session_id)
                    except Exception as exc:  # noqa: BLE001 -- resume hook must never raise
                        logger.debug(
                            "_remount_session_kinds failed on show: {}",
                            type(exc).__name__,
                        )
            project_pi = getattr(
                runtime, "_project_pending_project_instruction_decisions", None
            )
            if callable(project_pi):
                try:
                    project_pi()
                except Exception as exc:  # noqa: BLE001 -- resume hook must never raise
                    logger.debug(
                        "_project_pending_project_instruction_decisions failed on show: {}",
                        type(exc).__name__,
                    )

        self._resume_hidden_project_instruction_decisions(runtime, view)
        self._request_console_attention_refresh(runtime)

    def _request_console_attention_refresh(self, runtime: Any) -> None:
        """Ask ConsoleRuntime to recompute attention/receipt state after visibility changes."""
        refresh_attention = getattr(runtime, "request_console_attention_refresh", None)
        if callable(refresh_attention):
            try:
                refresh_attention()
            except Exception as exc:  # noqa: BLE001 -- visibility transition must never raise
                logger.debug(
                    "request_console_attention_refresh failed during visibility change: {}",
                    type(exc).__name__,
                )

    def _resume_hidden_project_instruction_decisions(
        self, runtime: Any, view: Any
    ) -> None:
        """Resume timers for project-instruction modals that stayed mounted across hide."""
        generation = getattr(runtime, "_attached_generation", None)
        lock = getattr(runtime, "_project_decision_lock", None)
        dispatch_map = getattr(runtime, "_project_dispatch_decisions", None)
        if generation is None or lock is None or not isinstance(dispatch_map, dict):
            return
        session_module = getattr(view, "_session", None)
        modals = getattr(session_module, "_project_instruction_decision_modals", None)
        try:
            screen_stack = tuple(getattr(self, "screen_stack", ()))
        except Exception:  # noqa: BLE001 -- screen-free test doubles have no screen_stack
            screen_stack = ()
        try:
            top_screen = getattr(self, "screen", None)
        except Exception:  # noqa: BLE001 -- screen-free test doubles have no active screen
            top_screen = None
        on_screen_fn = getattr(runtime, "_console_is_on_screen", None)
        console_on_screen = bool(on_screen_fn()) if callable(on_screen_fn) else False
        with lock:
            for decision_id, decision in dispatch_map.items():
                if (
                    getattr(decision, "projected_generation", None) != generation
                    or getattr(decision, "answerable_since", None) is not None
                ):
                    continue
                completed = getattr(decision, "completed", None)
                if completed is not None and completed.is_set():
                    continue
                if isinstance(modals, dict) and decision_id in modals:
                    modal = modals[decision_id]
                    is_live = modal is top_screen or modal in screen_stack
                else:
                    is_live = console_on_screen
                if is_live:
                    decision.answerable_since = time.monotonic()

    def set_presentation_hidden(self, hidden: bool) -> None:
        """Toggle whether the host's Textual presentation is hidden (ADR-385 Rule 3).

        Transitioning ``False -> True`` captures any live unexpired toasts so
        they cannot expire unseen, pauses local ADR-336 decision clocks and
        project-instruction timers, and starts queuing new notices. Transitioning
        ``True -> False`` flushes queued notices (plus an omitted-count summary
        if any overflowed) in FIFO order onto the visible Textual UI, resumes
        local decision clocks, acknowledges deferred receipts, and re-projects
        decisions raised while hidden.

        Ordering contract: callers MUST invoke ``set_presentation_hidden(False)``
        only AFTER the terminal driver has resumed emitting writes and any
        ``batch_update()`` hold has been released; otherwise flushed toast
        timers and resumed decision clocks would start ticking before pixels
        reach the user's terminal.
        """
        new_state = bool(hidden)
        queued: list[dict[str, Any]] = []
        dropped = 0
        had_live_toasts = False
        with self._hidden_notice_lock():
            old_state = self.presentation_hidden
            if new_state == old_state:
                return
            self.__dict__["_presentation_hidden"] = new_state
            queue = self.__dict__.get("_hidden_notices")
            if new_state:
                live_notifications = list(self.__dict__.get("_notifications") or ())
                unexpired = [
                    n for n in live_notifications if not getattr(n, "has_expired", False)
                ]
                if unexpired:
                    had_live_toasts = True
                    if queue is None:
                        queue = deque()
                        self.__dict__["_hidden_notices"] = queue
                    for item in reversed(unexpired):
                        raw_left = getattr(item, "time_left", None)
                        remaining = (
                            max(0.5, float(raw_left))
                            if isinstance(raw_left, (int, float))
                            and not isinstance(raw_left, bool)
                            else getattr(item, "timeout", None)
                        )
                        entry = {
                            "message": getattr(item, "message", ""),
                            "title": getattr(item, "title", ""),
                            "severity": getattr(item, "severity", "information"),
                            "timeout": remaining,
                            "markup": getattr(item, "markup", False),
                        }
                        self.__dict__["_hidden_notices_dropped"] = (
                            self.__dict__.get("_hidden_notices_dropped", 0)
                            + _enqueue_hidden_notice(queue, entry, prepend=True)
                        )
            else:
                if queue is not None:
                    while queue:
                        queued.append(queue.popleft())
                dropped = int(self.__dict__.get("_hidden_notices_dropped", 0))
                self.__dict__["_hidden_notices_dropped"] = 0

        if new_state and had_live_toasts:
            clear_fn = getattr(self, "clear_notifications", None)
            if callable(clear_fn):
                try:
                    clear_fn()
                except Exception as exc:  # noqa: BLE001 -- clearing live toasts must not fail hide
                    logger.debug(
                        "clear_notifications failed during hide: {}",
                        type(exc).__name__,
                    )

        try:
            if not new_state:
                if dropped > 0:
                    try:
                        super().notify(
                            f"{dropped} earlier notification(s) omitted while hidden.",
                            severity="warning",
                            markup=False,
                        )
                    except Exception:  # noqa: BLE001 -- flush failure must not block unhide refresh
                        pass
                for item in queued:
                    try:
                        super().notify(
                            item["message"],
                            title=item["title"],
                            severity=item["severity"],
                            timeout=item["timeout"],
                            markup=item["markup"],
                        )
                    except Exception:  # noqa: BLE001 -- flush failure must not block unhide refresh
                        pass
        finally:
            self._refresh_console_hidden_state(now_hidden=new_state)

    def _on_notify(self, event: Any) -> None:
        """Intercept in-flight Textual ``Notify`` messages that arrive after hiding."""
        prevent = getattr(event, "prevent_default", None)
        if callable(prevent):
            prevent()
        if self.presentation_hidden:
            notification = getattr(event, "notification", None)
            if notification is not None:
                self.notify(
                    getattr(notification, "message", ""),
                    title=getattr(notification, "title", ""),
                    severity=getattr(notification, "severity", "information"),
                    timeout=getattr(notification, "timeout", None),
                    markup=getattr(notification, "markup", False),
                )
            return
        super()._on_notify(event)

    def notify(
        self,
        message: str,
        *,
        title: str = "",
        severity: str = "information",
        timeout: float | None = None,
        markup: bool = True,
    ) -> None:
        """Display a toast, or retain it without expiring while host presentation is hidden."""
        listeners: tuple[Callable[[dict[str, Any]], None], ...] = ()
        entry: dict[str, Any] | None = None
        with self._hidden_notice_lock():
            if self.presentation_hidden:
                queue = self.__dict__.get("_hidden_notices")
                if queue is None:
                    queue = deque()
                    self.__dict__["_hidden_notices"] = queue
                entry = {
                    "message": message,
                    "title": title,
                    "severity": severity,
                    "timeout": timeout,
                    "markup": markup,
                }
                self.__dict__["_hidden_notices_dropped"] = (
                    self.__dict__.get("_hidden_notices_dropped", 0)
                    + _enqueue_hidden_notice(queue, entry)
                )
                listeners = tuple(self.__dict__.get("_hidden_notice_listeners") or ())
        if entry is not None:
            if listeners and not getattr(_HIDDEN_NOTICE_DISPATCH_TLS, "active", False):
                _HIDDEN_NOTICE_DISPATCH_TLS.active = True
                try:
                    for listener in listeners:
                        try:
                            listener(dict(entry))
                        except Exception as exc:  # noqa: BLE001 -- listener failure never blocks notify
                            logger.debug(
                                "Hidden-notice listener raised during notify(): {}",
                                type(exc).__name__,
                            )
                finally:
                    _HIDDEN_NOTICE_DISPATCH_TLS.active = False
            return
        super().notify(
            message,
            title=title,
            severity=severity,
            timeout=timeout,
            markup=markup,
        )
