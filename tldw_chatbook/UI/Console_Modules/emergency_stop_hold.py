"""TASK-33620.1: the Console's one cached view of the global emergency stop.

``tldw_chatbook/emergency_stop.py`` owns the durable switch. Before this
module the Console read it only inside a send's refusal, so once
``/emergency-stop``'s toast faded the header said "Ready", the status strip
was unchanged and Send looked live. Worse, the received-intent fast path
(PR #3023) skipped even that read: live on origin/dev 38c9d2edcf a send typed
during an active stop reached the provider.

The screen keeps one copy, ``ChatScreen._console_emergency_stop_copy``: the
stop's visible copy while it holds new work, ``""`` otherwise. It is written
here, and only here:

* on Console arrival, from a read made off the UI loop after first paint
  (``refresh``). The scheduler's per-tick read moved off the loop in
  TASK-33620.15.24; the Console adds no per-tick read back;
* by ``/emergency-stop`` and by the status strip's Clear (``run_command``,
  ``clear_from_strip``);
* by a send about to take the received-intent fast path
  (``received_send_held``), which reads the file itself, so a stop that
  another writer set still holds it.

The header, the status strip, Send's reason and the empty transcript read
that copy; none of them touches the file. The copy is fixed text (the
reason the user typed is left out): it lands in a markup-parsed Static and
toasts, and a free-text reason must not be parsed as markup there.
"""

from __future__ import annotations

import asyncio
from contextvars import copy_context
from pathlib import Path
from threading import Event
from typing import Any

from loguru import logger

from tldw_chatbook import emergency_stop
from tldw_chatbook.emergency_stop import (
    EmergencyStopState,
    clear_emergency_stop,
    read_emergency_stop,
    resolved_emergency_stop_path,
    set_emergency_stop,
)


def default_emergency_stop_path() -> Path:
    """Resolve the stop path via the module so later patches are always honored."""
    return emergency_stop.default_emergency_stop_path()

#: ``/emergency-stop <word>`` arguments that lift the stop (TASK-26004).
CLEAR_ARGUMENTS = frozenset({"clear", "off", "resume"})

#: What every Console surface says while the stop holds new work.
HELD_COPY = EmergencyStopState(active=True).visible_copy()

#: TASK-33620.1.12: tool calls, hook actions and /research are held too.
ACTIVATED_NOTICE = (
    "Emergency stop ACTIVE — new runs, tool calls, hook actions, research and "
    "scheduled dispatches are held. Run /emergency-stop clear to resume."
)
CLEARED_NOTICE = "Emergency stop cleared — new work may start."


def held(screen: Any) -> bool:
    """Whether the screen's cached view says the stop holds new work."""
    return bool(screen._console_emergency_stop_copy)


def note_state(
    screen: Any,
    path: Path,
    state: EmergencyStopState,
    *,
    announce: bool = False,
    force_resume: bool = False,
) -> None:
    """Record ``state`` as the screen's view of the stop; repaint what moved.

    Args:
        screen: The Console screen.
        path: The stop file the state was read from or written to.
        state: The stop's state.
        announce: Console arrival: when this is the screen's first view of
            the stop and it is active, say so once (AC#5, a stop persisted
            from an earlier session holds scheduled dispatches too).
        force_resume: Explicit clear on this Console: resume any chains paused
            for the stop even when this screen's cached view was already clear
            (e.g. the stop was activated externally).
    """
    first_view = getattr(screen, "_console_emergency_stop_path", None) is None
    _note_newer_view(screen)
    screen._console_emergency_stop_path = Path(path)
    copy = HELD_COPY if state.active else ""
    changed = copy != screen._console_emergency_stop_copy
    screen._console_emergency_stop_copy = copy
    if announce and first_view and copy:
        screen.app_instance.notify(copy, severity="warning", markup=False)
    if changed and screen.is_mounted:
        # Header, strip, Send and the empty transcript all re-read the copy.
        screen._sync_console_control_bar()
    if not copy:
        watch = getattr(screen, "_console_emergency_stop_watch", None)
        if watch is not None and not watch.done():
            watch.cancel()
        if changed or force_resume:
            _resume_held_work(screen)
    if changed and copy and screen.is_mounted:
        _watch_while_held(screen)


#: TASK-33620.1.1: while the view says held, the stop is re-read this often,
#: off the UI loop, so a stop cleared elsewhere (another instance, or the file
#: deleted by hand) is noticed and the work it held resumes by itself.
HELD_POLL_SECONDS = 3.0


def _watch_while_held(screen: Any) -> None:
    """Start the held view's poll, unless one is already running."""
    task = getattr(screen, "_console_emergency_stop_watch", None)
    if task is not None and not task.done():
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    screen._console_emergency_stop_watch = loop.create_task(_poll_while_held(screen))


async def _poll_while_held(screen: Any) -> None:
    """Re-read the stop until the view is clear or the screen is unmounted.

    Each read is ``refresh``'s worker-thread read; a clear it sees runs the
    same held-to-clear transition as this Console's own Clear.
    """
    failure = None
    while True:
        await asyncio.sleep(HELD_POLL_SECONDS)
        if not screen.is_mounted or not held(screen):
            return
        try:
            await refresh(screen)
        except Exception as exc:  # noqa: BLE001 -- one failed step never ends the poll
            if type(exc).__name__ != failure:
                failure = type(exc).__name__
                # The type only: an error's message may name a path.
                logger.warning(
                    "emergency-stop poll step failed (error_type={}); still polling",
                    failure,
                )
        else:
            failure = None


#: TASK-33620.1.1: resumes in flight, kept until they finish.
_RESUMES: set[asyncio.Task] = set()


def _resume_held_work(screen: Any) -> None:
    """The stop was cleared: the automatic turns it held continue.

    TASK-33620.1.1. Queued prompts it paused drain again and a waiting wake is
    retried (``console_automatic_submission.resume_after_emergency_stop``),
    whoever cleared the stop: this Console's command or strip, or another
    instance whose clear a read here observed.
    """
    controller = getattr(screen, "_console_chat_controller", None)
    if controller is None:
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    from tldw_chatbook.Chat.console_automatic_submission import (
        resume_after_emergency_stop,
    )

    task = loop.create_task(resume_after_emergency_stop(controller))
    _RESUMES.add(task)
    task.add_done_callback(_resume_finished)


def _resume_finished(task: asyncio.Task) -> None:
    _RESUMES.discard(task)
    if task.cancelled():
        return
    error = task.exception()
    if error is not None:
        # The type only: an error's message may name a path or a prompt.
        logger.warning(
            "resume after the emergency stop failed (error_type={})",
            type(error).__name__,
        )


def _note_newer_view(screen: Any) -> None:
    """Count a change to the view, so an arrival read older than it is dropped."""
    screen._console_emergency_stop_serial = _view_serial(screen) + 1


def _view_serial(screen: Any) -> int:
    return getattr(screen, "_console_emergency_stop_serial", 0)


def _read_default_stop() -> tuple[Path, EmergencyStopState]:
    path = resolved_emergency_stop_path()
    return path, read_emergency_stop(path)


async def refresh(screen: Any) -> None:
    """Read the stop off the UI loop and record it (Console arrival).

    Resolving the default path is a guarded config read and the read is file
    I/O, so both run on a worker thread (the TASK-33620.15.24 rule). A write
    or a send's own read recorded while this read was in flight is newer than
    it, so this result is then dropped rather than restoring a stale view.
    """
    serial = _view_serial(screen)
    try:
        path, state = await asyncio.to_thread(_read_default_stop)
    except Exception as exc:  # noqa: BLE001 -- an unknown state leaves the view unknown
        # The type only: a path-resolution error's message names the data dir.
        logger.debug(
            "emergency-stop arrival read failed (error_type={})", type(exc).__name__
        )
        return
    if screen.is_mounted and _view_serial(screen) == serial:
        note_state(screen, path, state, announce=True)


def received_send_held(screen: Any) -> bool:
    """Whether a send must leave the received-intent fast path for the stop.

    AC#7: the fast path skips ``send_refusal_copy``, so it asks here. It
    reads the file (one small read per send, as every send did before
    #3023) rather than trusting the cached view, so a stop set by another
    writer still holds the send. ``True`` sends the draft down the dispatch
    path, whose own gates refuse it with the copy.
    """
    if held(screen):
        return True
    path = getattr(screen, "_console_emergency_stop_path", None)
    if path is None:
        # The arrival read has not landed (or failed). Resolving the path here
        # would be a guarded config read on the UI loop; the dispatch path
        # reads the stop itself.
        return True
    try:
        state = read_emergency_stop(path)
    except Exception:  # noqa: BLE001 -- doubt holds: the dispatch path decides
        return True
    if state.active:
        note_state(screen, path, state)
    return state.active


def still_held(screen: Any) -> bool:
    """Whether a refusal from the cached hold is still true.

    The view is refreshed on arrival and by this Console's own writes, so a
    stop that another app instance cleared on the same profile would keep
    Send refused until the next arrival. A send the cached view would refuse
    reads the file first (one small read, only while the view says held); a
    cleared file lifts the hold everywhere and lets the send through. On the
    rare cold-start / failed-arrival path where ``_console_emergency_stop_path``
    is still ``None``, this falls back synchronously to the shared fail-safe
    reader and schedules an off-loop re-read to cache the path.
    """
    if not held(screen):
        return False
    path = getattr(screen, "_console_emergency_stop_path", None)
    if path is None:
        state = emergency_stop.current_emergency_stop()
        if not state.active:
            _note_newer_view(screen)
            _reread(screen)
            screen._console_emergency_stop_copy = ""
            if screen.is_mounted:
                screen._sync_console_control_bar()
            return False
        _reread(screen)
        if state.reason == emergency_stop.STATE_UNAVAILABLE_REASON:
            screen._console_emergency_stop_copy = emergency_stop.held_copy(state)
        return True
    state = read_emergency_stop(path)  # Never raises: an unreadable file holds.
    note_state(screen, path, state)
    return state.active


def raw_cli_refusal(screen: Any) -> str:
    """The stop's refusal copy for a raw CLI draft, or "" when it may run.

    TASK-33620.1, owner decision 2026-11-23 ("hold raw CLI too"): the stop
    holds everything the composer can start. A held view re-reads the file
    first (a stop cleared elsewhere lets the command run); an unheld view
    reads it too, so a stop set elsewhere holds.

    Review 2026-11-23: an unknown view is not "off". Until the arrival read
    lands, or for the whole session when it failed, the shared fail-safe
    reader decides (``emergency_stop.current_emergency_stop``, TASK-33620.1.12:
    a cached resolved path, then the file), and the arrival read is asked for
    again so the view learns the path. A stop that cannot be read at all
    holds with the shared ``STATE_UNAVAILABLE_COPY`` (clearing would write to
    the same unreachable folder, so it is not offered).
    """
    if held(screen):
        return screen._console_emergency_stop_copy if still_held(screen) else ""
    path = getattr(screen, "_console_emergency_stop_path", None)
    if path is None:
        state = emergency_stop.current_emergency_stop()  # Fail-safe: doubt holds.
        _reread(screen)
        if not state.active:
            return ""
        if state.reason == emergency_stop.STATE_UNAVAILABLE_REASON:
            return emergency_stop.held_copy(state)
        _show_unresolved_hold(screen)
        return HELD_COPY
    state = read_emergency_stop(path)  # Never raises: an unreadable file holds.
    note_state(screen, path, state)
    return (screen._console_emergency_stop_copy or HELD_COPY) if state.active else ""


def _show_unresolved_hold(screen: Any) -> None:
    """Show an active stop the shared reader found before the view knows its path.

    The view serial is left alone, so the arrival read (in flight, or asked
    for again) still lands and records the path and state.
    """
    if screen._console_emergency_stop_copy == HELD_COPY:
        return
    screen._console_emergency_stop_copy = HELD_COPY
    if screen.is_mounted:
        screen._sync_console_control_bar()


def _reread(screen: Any) -> None:
    """Ask for the arrival read again (it failed, or never landed)."""
    reread = refresh(screen)
    try:
        screen.run_worker(
            reread,
            exclusive=True,
            group="console-emergency-stop-reread",
            name="console-emergency-stop-reread",
        )
    except Exception:  # noqa: BLE001 -- the next raw command asks again
        reread.close()


async def run_command(screen: Any, parse: Any) -> bool:
    """``/emergency-stop [clear|<reason>]``: the global stop (TASK-26004).

    Holds all NEW agent runs and scheduled dispatches, and every tool call of
    a run already going (TASK-33620.1.12); a call already executing finishes.
    The state survives a restart. ``clear``/``off``/``resume``
    lifts it. The screen's view changes with the file, so the header, strip
    and Send show the hold until it is cleared (TASK-33620.1). The path
    lookup and the fsynced write run off the UI loop.
    """
    from .command_draft import CAPTURED_COMMAND_DRAFT, take_command_draft

    composer = screen._console_composer_or_none()
    captured = CAPTURED_COMMAND_DRAFT.get()
    if captured is None and composer is not None:
        captured = composer.capture_draft_for_send()
    arg = (parse.args or "").strip()
    active = arg.lower() not in CLEAR_ARGUMENTS
    state = EmergencyStopState(active=active, reason=arg if active else "")
    if await _write_off_loop(screen, state):
        if captured is not None and composer is screen._console_composer_or_none():
            token = CAPTURED_COMMAND_DRAFT.set(captured)
            try:
                take_command_draft(composer, screen._clear_console_composer_draft)
            finally:
                CAPTURED_COMMAND_DRAFT.reset(token)
        if active:
            screen.app_instance.notify(ACTIVATED_NOTICE, severity="warning")
        else:
            screen.app_instance.notify(CLEARED_NOTICE)
    return True


async def clear_from_strip(screen: Any) -> None:
    """The status strip's Clear: lift the stop (AC#2)."""
    if await _write_off_loop(screen, EmergencyStopState(active=False)):
        screen.app_instance.notify(CLEARED_NOTICE)


async def _write_off_loop(screen: Any, state: EmergencyStopState) -> bool:
    """Write ``state`` to the stop file on a worker thread, then record it.

    Returns whether the write landed. A refused write (a read-only data
    directory, a full disk) is reported, never raised: raised, it escaped the
    command's worker or the strip's message handler and closed the app. The
    view then follows what the file actually says. One app admits one write
    at a time, across disposable screens and command/chip entry points. Its
    native Future remains owned until physical retirement, even if the caller
    is cancelled; a later instruction must retry after that write finishes.
    """
    app = screen.app_instance
    try:
        pending_write = app.console_emergency_stop_write
    except AttributeError:
        pending_write = None
    if pending_write is not None:
        app.notify(
            "Emergency stop is already being changed; wait for it to finish, then retry.",
            severity="warning",
        )
        return False
    _note_newer_view(screen)  # An arrival read already in flight is older.

    def write() -> tuple[Path, EmergencyStopState, Exception | None]:
        # The one cached path every reader shares, not the path pinned at
        # arrival: after a data-folder move the readers follow the new one.
        path = resolved_emergency_stop_path()
        try:
            if state.active:
                set_emergency_stop(path, reason=state.reason)
            else:
                clear_emergency_stop(path)
        except Exception as exc:  # noqa: BLE001 -- reported below, never raised
            return path, read_emergency_stop(path), exc
        return path, state, None

    verb = "set" if state.active else "clear"
    context = copy_context()
    submission = Event()
    future = None

    def invoke():
        # Executor submission may enqueue before raising while starting a
        # thread. Only a successfully returned Future permits the file effect.
        submission.wait()
        if future is not None:
            return context.run(write)
        return None

    try:
        future = asyncio.get_running_loop().run_in_executor(None, invoke)
    except Exception as exc:  # noqa: BLE001 -- no write was admitted
        _report_write_failure(screen, verb, exc, None)
        return False
    finally:
        submission.set()
    app.console_emergency_stop_write = future
    cancelled = False
    success = False
    try:
        while not future.done():
            try:
                await asyncio.shield(future)
            except asyncio.CancelledError:
                cancelled = True
            except Exception:  # noqa: BLE001 -- consume the exact outcome below
                break
        try:
            path, recorded, error = future.result()
        except Exception as exc:  # noqa: BLE001 -- the path itself did not resolve
            _report_write_failure(screen, verb, exc, None)
        else:
            note_state(
                screen,
                path,
                recorded,
                force_resume=(not state.active and error is None),
            )
            success = error is None
            if error is not None:
                _report_write_failure(screen, verb, error, recorded)
    finally:
        if app.console_emergency_stop_write is future:
            app.console_emergency_stop_write = None
    if cancelled:
        raise asyncio.CancelledError
    return success


def _report_write_failure(
    screen: Any, verb: str, exc: Exception, state: EmergencyStopState | None
) -> None:
    """Say the stop was not changed, and what it is now (when that is known)."""
    # The type only: an OSError's message names the data directory.
    error_type = type(exc).__name__
    logger.warning("emergency-stop {} failed (error_type={})", verb, error_type)
    now = "" if state is None else f" It is {'on' if state.active else 'off'}."
    if state is not None and state.active and verb == "clear":
        now = " It is still on."
    screen.app_instance.notify(
        f"Couldn't {verb} the emergency stop ({error_type}).{now}",
        severity="error",
        markup=False,
    )
