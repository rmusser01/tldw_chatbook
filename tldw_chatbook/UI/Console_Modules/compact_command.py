"""`/compact` and the palette's Compact entry: run Compact now (TASK-33621.4).

Compact now used to live only at the bottom of Chat settings ▸ Context and
memory. The command runs the same controller action, so it compacts exactly
what that button does, and reports the outcome in the chat it ran for.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
import inspect
from typing import Any

from loguru import logger

from tldw_chatbook.Chat.console_context_compaction import ManualSummaryPreview

from .command_handoff import COMMAND_ORIGIN, CommandOrigin, refuse_if_chat_changed

#: The toast shown while the summary call runs; the row reports the outcome.
COMPACTING_COPY = "Compacting older turns (one model call)…"
_IMMEDIATE_FLAGS = frozenset({"--now", "--force"})


def capture_compact_origin(screen: Any) -> CommandOrigin | None:
    """Capture slash origin or palette chat before scheduling its worker."""
    origin = COMMAND_ORIGIN.get()
    if origin is not None:
        return origin
    session_id = screen._ensure_console_chat_controller().store.active_session_id
    return CommandOrigin(screen, session_id) if session_id is not None else None


def _has_immediate_flag(args: str) -> bool:
    """Return True when command arguments request bypassing preview confirmation."""
    return any(token in _IMMEDIATE_FLAGS for token in str(args or "").split())


def _latest_persisted_user_message_id(controller: Any, session_id: str) -> str | None:
    """Return the latest persisted user message id on ``session_id``'s active path."""
    store = getattr(controller, "store", None)
    active_ids_fn = getattr(store, "active_path_message_ids", None)
    get_message = getattr(store, "get_message", None)
    if not callable(active_ids_fn) or not callable(get_message):
        return None
    try:
        active_ids = list(active_ids_fn(session_id))
    except Exception:  # noqa: BLE001 - preview lookup falls open
        return None
    for message_id in reversed(active_ids):
        try:
            message = get_message(message_id)
        except Exception:  # noqa: BLE001 - preview lookup falls open
            continue
        role = getattr(message, "role", None)
        role_value = getattr(role, "value", role)
        if (
            str(role_value).lower() == "user"
            and getattr(message, "persisted_message_id", None) is not None
        ):
            return str(message_id)
    return None


async def _load_compact_preview(
    controller: Any,
    session_id: str,
    preview_compact: Callable[[str], Awaitable[Any]] | None,
) -> tuple[ManualSummaryPreview | None, str | None, str | None]:
    """Resolve an optional compaction preview without triggering a model call.

    Returns:
        ``(preview, anchor_message_id, blocked_copy)``.
    """
    explicit_preview = preview_compact or getattr(controller, "preview_compact", None)
    if callable(explicit_preview):
        try:
            result = await explicit_preview(session_id)
        except Exception:  # noqa: BLE001 - preview errors fall open
            return None, None, None
        if isinstance(result, ManualSummaryPreview):
            return result, None, None
        if getattr(result, "accepted", None) is False and getattr(
            result, "visible_copy", ""
        ):
            return None, None, str(result.visible_copy)
        return None, None, None

    preview_summarize = getattr(controller, "preview_summarize", None)
    if not callable(preview_summarize):
        return None, None, None
    anchor_id = _latest_persisted_user_message_id(controller, session_id)
    if anchor_id is None:
        return None, None, None
    try:
        result = await preview_summarize(anchor_id, from_here=False)
    except Exception:  # noqa: BLE001 - preview errors fall open
        return None, None, None
    if isinstance(result, ManualSummaryPreview):
        return result, anchor_id, None
    if getattr(result, "accepted", None) is False and getattr(
        result, "visible_copy", ""
    ):
        return None, None, str(result.visible_copy)
    return None, None, None


def _build_preview_modal(screen: Any, preview: ManualSummaryPreview) -> Any:
    """Build the confirmation modal lazily to stay off the boot import path."""
    factory = getattr(screen, "_build_compact_preview_modal", None)
    if callable(factory):
        return factory(preview)
    from tldw_chatbook.Widgets.Console.console_summarize_preview_modal import (
        ConsoleSummarizePreviewModal,
    )

    return ConsoleSummarizePreviewModal(preview)


def _accepts_focus_kwarg(fn: Callable[..., Any]) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return "focus" in params or any(
        param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values()
    )


async def run_compact_command(
    screen: Any,
    *,
    origin: CommandOrigin | None,
    immediate: bool = False,
    force: bool = False,
    args: str = "",
    preview_compact: Callable[[str], Awaitable[Any]] | None = None,
) -> bool:
    """Compact the admitted chat's older turns and post the outcome there.

    When invoked interactively without ``immediate``/``force`` (or
    ``--now``/``--force`` in ``args``) and a modal host + preview are
    available, opens ``ConsoleSummarizePreviewModal`` so the operator can
    review turns summarized, token delta, and an optional focus topic before
    any billable model call runs.

    Args:
        screen: The Console screen (its controller, system-row append, sync
            and notify).
        origin: Chat captured by the action before its worker was scheduled.
        immediate: Skip the interactive preview modal and compact directly.
        force: Skip the interactive preview modal and compact directly.
        args: Optional raw slash-command arguments (supports ``--now``/``--force``).
        preview_compact: Optional async preview callback returning a
            ``ManualSummaryPreview``.

    Returns:
        True when conversation memory was updated.
    """

    if origin is None:
        await screen._append_native_console_system_message("No chat to compact.")
        return False
    if origin.screen is not screen or refuse_if_chat_changed("compact", origin=origin):
        return False
    controller = screen._ensure_console_chat_controller()
    session_id = origin.session_id

    focus = ""
    anchor_message_id: str | None = None
    skip_preview = immediate or force or _has_immediate_flag(args)
    if not skip_preview:
        host_app = None
        try:
            host_app = screen.app
        except Exception:
            host_app = None
        if host_app is None:
            host_app = getattr(screen, "app_instance", None)
        try:
            push_screen_wait = host_app.push_screen_wait if host_app is not None else None
        except AttributeError:
            push_screen_wait = None
        if callable(push_screen_wait):
            preview, anchor_message_id, blocked_copy = await _load_compact_preview(
                controller, session_id, preview_compact
            )
            if origin.screen is not screen or refuse_if_chat_changed(
                "compact", origin=origin
            ):
                return False
            if blocked_copy:
                await screen._append_native_console_system_message(
                    blocked_copy, session_id=session_id
                )
                await screen._sync_native_console_chat_ui()
                return False
            if preview is not None:
                modal_result = await push_screen_wait(
                    _build_preview_modal(screen, preview)
                )
                if modal_result is None:
                    return False
                if origin.screen is not screen or refuse_if_chat_changed(
                    "compact", origin=origin
                ):
                    return False
                focus = modal_result.strip() if isinstance(modal_result, str) else ""

    screen.notify(COMPACTING_COPY, markup=False)
    # Shielded like the settings button's run: leaving Console does not
    # abandon a summary call that is already billed.
    summarize_up_to = getattr(controller, "summarize_up_to", None)
    use_preview_summarize = bool(
        anchor_message_id is not None and callable(summarize_up_to)
    )
    if use_preview_summarize:
        coro = (
            summarize_up_to(anchor_message_id, focus=focus)
            if _accepts_focus_kwarg(summarize_up_to)
            else summarize_up_to(anchor_message_id)
        )
    elif focus and _accepts_focus_kwarg(controller.compact_context_now):
        coro = controller.compact_context_now(session_id, focus=focus)
    else:
        coro = controller.compact_context_now(session_id)
    task = asyncio.ensure_future(coro)
    try:
        outcome = await asyncio.shield(task)
        if use_preview_summarize:
            compacted = bool(getattr(outcome, "accepted", False))
            if compacted:
                fleet_wake = getattr(controller, "_fleet_wake", None)
                release = getattr(fleet_wake, "release_compaction_pause", None)
                if callable(release):
                    release(session_id)
            copy = (
                "Conversation memory updated."
                if compacted
                else str(
                    getattr(outcome, "visible_copy", "")
                    or "Conversation compaction failed."
                )
            )
        else:
            compacted, copy = outcome
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - a command reports, never crashes
        # The type only: a provider error's text can carry request details.
        logger.warning(
            "Console /compact failed (exception_type={})", type(exc).__name__
        )
        compacted, copy = (
            False,
            "Conversation compaction failed.",
        )
    await screen._append_native_console_system_message(copy, session_id=session_id)
    await screen._sync_native_console_chat_ui()
    return bool(compacted)
