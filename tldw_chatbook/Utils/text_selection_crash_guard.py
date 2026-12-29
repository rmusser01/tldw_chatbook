"""App-level guards for Textual defects, composed into ``TextualAppGuards``.

Six App mixins live here, and ``TldwCli`` carries them through the one
``TextualAppGuards`` base: ``EagerTaskFactoryRunTestGuard`` (TASK-45709:
aligns ``run_test()`` with ``App.run_async``'s ``asyncio.eager_task_factory``),
``TextSelectionCrashGuard`` (task-14903, this docstring),
``ThreadWorkerContextGuard`` (TASK-33264, see its class),
``UserInputTap`` (TASK-33620.15.3: keeps the idle heap re-freeze off typing),
``DetachedFocusGuard`` (TASK-34000.26: a removed widget under focus must
not swallow the next key) and ``RepaintClickGuard`` (TASK-49936: a click must
not get lost while the control under it is being replaced).
The aggregate also selects a resize-capable native Windows driver (TASK-40260)
and elsewhere one that outlives its terminal (TASK-48440),
and on Windows ``ThreadWorkerContextGuard`` keeps Textual's timer sleeps off the
default executor (TASK-38462, ``install_windows_timer_sleep``) and asks Windows
not to power-throttle the app (TASK-40608, ``opt_out_of_windows_power_throttling``).
It tracks clipboard write intent so older asynchronous copies cannot publish
over a later user copy (TASK-37300).
They share a module so a new App-level guard costs neither another ``app.py``
line (size ratchet) nor another boot-path module (ADR-097 census).

The bug (present in Textual 8.2.8, the newest 8.x at the time of writing --
no fixed patch release exists inside this app's ``>=8.0.0,<9`` pin):

``Screen._forward_event``'s MouseDown branch begins a text selection by
resolving the clicked widget through ``Screen.get_widget_and_offset_at``,
which reads the COMPOSITOR's cached ``layers_visible`` map -- a snapshot
built at the last reflow. A widget pruned from the DOM mid-recompose
(``widget.parent`` already ``None``) stays resolvable in that stale map
until the next layout pass runs. For such a detached widget,
``Widget.region`` swallows ``NoScreen``/``NoWidget`` and returns
``NULL_REGION``, which drives ``get_widget_and_offset_at`` into its
``x < 0 or y < 0`` clamp branch and returns a NON-``None`` offset -- so
``_forward_event`` takes the content path::

    container = content_widget.parent        # None: widget is detached
    ...
    event.screen_offset - container.region.offset
    AttributeError: 'NoneType' object has no attribute 'region'

The exception propagates out of ``App.on_event`` (which called
``self.screen._forward_event(event)`` synchronously), reaches the message
pump's ``_handle_exception``, and terminates the whole application --
observed live in task-4023's verification as a click on the Library
Search/RAG canvas's ``#library-rag-query-quiet-line`` Static ~1s after a
50->24-row terminal resize. Reproduced deterministically in
``Tests/App/test_text_selection_crash_guard.py``.

Why THIS seam: the crash happens during event FORWARDING, before any
widget/screen handler dispatch, so no ``on_mouse_down`` handler anywhere
can intercept it; ``BaseAppScreen._forward_event`` would miss modal and
non-``BaseAppScreen`` screens; ``App._handle_exception`` is past the point
of recovery (the pump is already tearing down). Wrapping
``App.on_event`` -- the one dispatcher call every forwarded input event
passes through -- is the single choke point that covers every screen.

Why the filter cannot swallow real bugs: a caught ``AttributeError`` is
re-raised unless ALL of these hold -- the event is a ``MouseDown``, the
RAISING frame (innermost traceback frame) is Textual's own
``screen.py::_forward_event``, and that frame's ``container`` local is
``None``. That is exactly the selection-begin block dereferencing a
detached widget's parent, and nothing else. The check is deliberately
version-coupled to Textual internals and fails OPEN: if a future Textual
renames the function or the local, the predicate stops matching and the
exception propagates again (loudly), rather than the guard silently
eating unknown errors. The pinned reproduction test breaks alongside it.
"""

from __future__ import annotations

import asyncio
import collections
import contextvars
import errno
import os
import queue
import re
import sys
import threading
import time
from collections.abc import AsyncIterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager
from types import FrameType
from typing import Any, Callable, Literal, NamedTuple, Optional, cast

from loguru import logger
from textual import constants, events
from textual import timer as textual_timer
from textual.driver import Driver
from textual.errors import NoWidget
from textual.geometry import Offset, Region
from textual.message import Message
from textual.screen import Screen
from textual.widget import Widget

from tldw_chatbook.Utils.app_shutdown import termination_requested
from tldw_chatbook.Utils.ui_responsiveness import note_user_input

__all__ = [
    "DetachedFocusGuard",
    "EagerTaskFactoryRunTestGuard",
    "FreshContextExecutor",
    "RepaintClickGuard",
    "TextSelectionCrashGuard",
    "TextualAppGuards",
    "ThreadWorkerContextGuard",
    "UserInputTap",
    "install_windows_timer_sleep",
    "match_selection_begin_container_crash",
    "opt_out_of_windows_power_throttling",
    "reset_task_factory_override_mode",
    "set_task_factory_override_mode",
    "task_factory_override_mode",
]

TaskFactoryOverrideMode = Literal["eager", "lazy"]

#: Per-context override set by ``Tests.textual_test_harness.eager_task_factory_loop``
#: so explicit ``"lazy"`` test runs stay lazy even under ``TextualAppGuards.run_test()``.
_TASK_FACTORY_OVERRIDE_MODE: contextvars.ContextVar[TaskFactoryOverrideMode | None] = (
    contextvars.ContextVar("tldw_task_factory_override_mode", default=None)
)


def task_factory_override_mode() -> TaskFactoryOverrideMode | None:
    """Return the active task-factory override mode (``"eager"``, ``"lazy"``, or ``None``)."""
    return _TASK_FACTORY_OVERRIDE_MODE.get()


def set_task_factory_override_mode(
    mode: TaskFactoryOverrideMode | None,
) -> contextvars.Token[TaskFactoryOverrideMode | None]:
    """Set the active task-factory override mode for the current context.

    Args:
        mode: ``"eager"``, ``"lazy"``, or ``None``.

    Returns:
        The contextvars token for :func:`reset_task_factory_override_mode`.
    """
    return _TASK_FACTORY_OVERRIDE_MODE.set(mode)


def reset_task_factory_override_mode(
    token: contextvars.Token[TaskFactoryOverrideMode | None],
) -> None:
    """Restore the task-factory override mode captured in ``token``."""
    _TASK_FACTORY_OVERRIDE_MODE.reset(token)


def _raising_frame(error: BaseException) -> Optional[FrameType]:
    """The frame the exception was actually raised in, or None."""
    traceback = error.__traceback__
    if traceback is None:
        return None
    while traceback.tb_next is not None:
        traceback = traceback.tb_next
    return traceback.tb_frame


def match_selection_begin_container_crash(
    error: BaseException, event: object
) -> Optional[str]:
    """Match EXACTLY the task-14903 signature; anything else is not ours.

    Args:
        error: The exception that escaped event dispatch.
        event: The event whose dispatch raised ``error``.

    Returns:
        A short, log-safe description of the crash target (widget repr --
        Textual reprs carry id/classes, never content) when ``error`` is
        precisely Textual's selection-begin ``container = None``
        AttributeError for a ``MouseDown``; ``None`` for everything else,
        in which case the caller must re-raise.
    """
    if not isinstance(error, AttributeError):
        return None
    if not isinstance(event, events.MouseDown):
        return None
    frame = _raising_frame(error)
    if frame is None:
        return None
    code = frame.f_code
    if code.co_name != "_forward_event":
        return None
    filename = code.co_filename.replace("\\", "/")
    if not filename.endswith("textual/screen.py"):
        return None
    frame_locals = frame.f_locals
    if "container" not in frame_locals or frame_locals["container"] is not None:
        return None
    select_widget = frame_locals.get("select_widget")
    return repr(select_widget) if select_widget is not None else "<unknown widget>"


class TextSelectionCrashGuard:
    """App mixin: survive Textual's selection-begin crash on a stale click.

    Add BEFORE ``App`` in the base list (``class TldwCli(
    TextSelectionCrashGuard, ..., App[None])``). See the module docstring
    for the crash mechanics and why this is the narrowest viable seam.
    """

    async def on_event(self, event: events.Event) -> None:
        try:
            await super().on_event(event)  # type: ignore[misc]
        except AttributeError as error:
            target = match_selection_begin_container_crash(error, event)
            if target is None:
                raise
            # Complete the branch Textual aborted, exactly as its own
            # "target is not selectable" path would have
            # (screen.py: ``self._select_state = None``), so a stale
            # selection start from a previous interaction cannot linger.
            try:
                self.screen._select_state = None  # type: ignore[attr-defined]
            except Exception:
                pass
            logger.warning(
                "Dropped a MouseDown that hit Textual's text-selection begin "
                "path while its target widget was mid-recompose (detached "
                "parent). The click was not delivered; the app stays alive "
                "(task-14903)."
            )


class _MostRecentIdleFirst:
    """A thread pool's work queue: items oldest first, idle threads newest first.

    ``queue.SimpleQueue`` wakes whichever idle thread its lock picks, so work
    done one piece after another moves from thread to thread (three threads
    took turns in a pool of six idle ones; a Console turn used a dozen), and
    whatever a thread keeps for itself is built once per thread: above all a
    SQLite connection to each store (TASK-40608: one Console turn opened 21
    connections that way). Here the thread that went idle last takes the next
    item, so that work stays on the threads already warm. A burst still
    spreads over as many threads as it needs, and items are still served in
    the order they were put.

    Nothing here holds a lock: every step is one atomic operation of a deque
    or a list. ``ThreadPoolExecutor`` calls ``put`` from a weak-reference
    callback, which may run at any point of another ``put`` or ``get`` on the
    same thread, where a lock already held would never be released.
    """

    def __init__(self) -> None:
        self._items: collections.deque[Any] = collections.deque()
        #: One held lock per sleeping thread; the one that went idle last is last.
        self._idle: list[Any] = []

    def put(self, item: Any) -> None:
        """Queue ``item`` and wake the thread that went idle last, if one sleeps."""
        self._items.append(item)
        self._wake()

    def _wake(self) -> None:
        try:
            self._idle.pop().release()
        except IndexError:
            pass

    def get(self, block: bool = True) -> Any:
        """Take the oldest item; with ``block``, sleep until one is put.

        Raises:
            queue.Empty: Nothing is queued and ``block`` is false.
        """
        try:
            return self._items.popleft()
        except IndexError:
            if not block:
                raise queue.Empty from None
        gate = threading.Lock()
        gate.acquire()
        while True:
            self._idle.append(gate)
            try:
                # A put between the look above and going idle saw no sleeper.
                item = self._items.popleft()
            except IndexError:
                gate.acquire()  # Sleep until a put releases this gate.
                try:
                    return self._items.popleft()
                except IndexError:
                    continue  # Another thread took it first: go idle again.
            try:
                self._idle.remove(gate)
            except ValueError:
                # A put chose this thread for its item meanwhile: pass that on.
                self._wake()
            return item

    def get_nowait(self) -> Any:
        """``get`` without sleeping."""
        return self.get(block=False)

    def qsize(self) -> int:
        """Items queued and not yet taken."""
        return len(self._items)

    def empty(self) -> bool:
        """Whether nothing is queued."""
        return not self._items


class FreshContextExecutor(ThreadPoolExecutor):
    """A ThreadPoolExecutor whose jobs never share a ``contextvars`` context.

    Its most recently idle thread takes the next job (``_MostRecentIdleFirst``).
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # ponytail: ``_work_queue`` is CPython's private name (3.12 to 3.14: a
        # ``queue.SimpleQueue`` that ``submit``, the workers and ``shutdown``
        # share). Any other shape keeps the stock queue, and
        # Tests/App/test_thread_pool_reuses_warm_threads.py then fails, so an
        # upgrade cannot drop this unnoticed.
        if type(self._work_queue) is queue.SimpleQueue and not self._threads:
            self._work_queue = _MostRecentIdleFirst()

    def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Future:
        """Schedule ``fn(*args, **kwargs)`` in a new, empty ``contextvars`` context.

        Args:
            fn: Callable to run on a pool thread.
            *args: Positional arguments for ``fn``.
            **kwargs: Keyword arguments for ``fn``.

        Returns:
            The future for the call. Context variables the job sets die with
            its context instead of staying on the pool thread.
        """
        return super().submit(contextvars.Context().run, fn, *args, **kwargs)


#: On Windows, a timer wait at least this long uses ``asyncio.sleep`` and holds
#: no thread: the ~15.6 ms Windows timer tick is at most ~6% of it.
_WINDOWS_COARSE_TIMER_WAIT = 0.25
#: Shorter waits' own pool, made on the first Windows ``Load``. 32 is asyncio's
#: own default-executor cap; at most 15 short waits ran at once in the GGUF
#: keyboard tests under the TASK-38206 proxy.
_windows_timer_pool: ThreadPoolExecutor | None = None


async def _windows_timer_sleep(secs: float) -> None:
    """Textual's timer sleep on Windows, kept off the loop's default executor.

    Args:
        secs: Seconds to wait.
    """
    if secs >= _WINDOWS_COARSE_TIMER_WAIT:
        await asyncio.sleep(secs)
        return
    # Textual's allowances (_win_sleep.py): 1 ms of overhead, no wait under
    # 0.5 ms -- but still a yield, as Textual's Windows sleep always gives one.
    sleep_for = secs - 0.001
    if sleep_for < 0.0005:
        await asyncio.sleep(0)
        return
    # CPython 3.11+ time.sleep is a high-resolution waitable timer on Windows,
    # the wait _win_sleep runs. A cancel returns at once; the thread finishes
    # its sub-0.25 s sleep and rejoins this pool, so a cancel needs no job.
    await asyncio.get_running_loop().run_in_executor(
        _windows_timer_pool, time.sleep, sleep_for
    )


def install_windows_timer_sleep() -> None:
    """Keep Textual's timer sleeps off the default executor on Windows (TASK-38462).

    Textual 8.2.8's Windows sleep (``textual/_win_sleep.py``) runs each timer
    wait as a blocking job on the loop's default executor and each cancel as a
    second one. That pool has min(32, cores + 4) threads, so three 24 h timers
    and a handful of minute timers park most of it, and ``thread=True``
    workers and a recompose's timer cancels queue behind them for tens of
    seconds (TASK-38206). Other platforms keep Textual's sleep untouched.
    """
    # ponytail: replaces a private Textual 8.2.8 seam (``textual.timer.sleep``,
    # the global Timer._run awaits), and waits of 0.25 s or more keep only the
    # Windows tick's precision. Tests/App/test_windows_timer_sleep.py fails
    # when a Textual upgrade moves the seam or stops using the default executor
    # on Windows; drop this function then (the upstream fix).
    global _windows_timer_pool
    if sys.platform != "win32":
        return
    if _windows_timer_pool is None:
        _windows_timer_pool = ThreadPoolExecutor(
            max_workers=32, thread_name_prefix="textual-timer"
        )
    textual_timer.sleep = _windows_timer_sleep


#: Turns :func:`opt_out_of_windows_power_throttling` on (``1``) or off (``0``).
POWER_THROTTLING_ENVIRONMENT_VARIABLE = "TLDW_POWER_THROTTLING_OPT_OUT"
#: ``ProcessPowerThrottling`` in ``PROCESS_INFORMATION_CLASS``.
_PROCESS_POWER_THROTTLING = 4
#: ``PROCESS_POWER_THROTTLING_STATE``: version 1; the control mask names the
#: policy this call decides (0x1, execution speed); the state mask is clear,
#: which switches that policy off for the process.
_NOT_THROTTLED = (1, 0x1, 0)


def _is_windows() -> bool:
    return sys.platform == "win32"


def _set_process_information(information_class: int, payload: bytes) -> bool:
    """``SetProcessInformation`` for this process; True when Windows accepted it."""
    import ctypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetProcessInformation.argtypes = (
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint32,
    )
    kernel.SetProcessInformation.restype = ctypes.c_int
    return bool(
        kernel.SetProcessInformation(
            kernel.GetCurrentProcess(), information_class, payload, len(payload)
        )
    )


def opt_out_of_windows_power_throttling() -> bool:
    """Ask Windows not to slow this process down as background work (TASK-40608).

    Windows 10 and later power-throttle a process they take for background
    work, and on a CPU with performance and efficiency cores that means the
    efficiency cores. Measured on 2026-11-28 (i5-14500, Windows 10 22H2, quiet
    machine): every one of the 250 marks of two Console turns was made on an
    efficiency core, and the turns took 4.4 and 5.8 s. With this request made
    by the app's own process 228 of 250 were on performance cores and the turns
    took 2.2 and 2.6 s. Above Normal priority changed nothing.

    The request is the documented one for work a person is waiting for:
    ``SetProcessInformation(ProcessPowerThrottling)`` with the execution-speed
    control bit set and its state bit clear. It pins the process to nothing and
    raises no priority: the scheduler still chooses the cores. A child process
    does not inherit it.

    On by default; off under pytest (``PYTEST_CURRENT_TEST``, the gate of the
    idle heap re-freeze and the screen pre-import: how a test runner's process
    is scheduled is the runner's business);
    ``TLDW_POWER_THROTTLING_OPT_OUT`` decides either way when set.

    Returns:
        True when Windows accepted the request. False on another platform,
        when switched off, and when Windows refused or lacks the call; the
        process is then scheduled as before. Never raises.
    """
    switch = os.environ.get(POWER_THROTTLING_ENVIRONMENT_VARIABLE)
    wanted = (
        "PYTEST_CURRENT_TEST" not in os.environ
        if switch is None
        else switch.strip().lower() not in ("", "0", "false", "no")
    )
    if not wanted or not _is_windows():
        return False
    try:
        return _set_process_information(
            _PROCESS_POWER_THROTTLING,
            b"".join(part.to_bytes(4, "little") for part in _NOT_THROTTLED),
        )
    except Exception:  # noqa: BLE001 - a scheduling request must never stop the app
        return False


class ThreadWorkerContextGuard:
    """App mixin: stop thread workers pinning departed screens (TASK-33264).

    Textual 8.2.8's ``Worker._run_threaded`` runs a sync callable as
    ``active_worker.set(self); return work()`` on the loop's default executor
    -- in the pool thread's OWN ``contextvars`` context -- and never resets it.
    Each pool thread therefore keeps its last Worker alive, and the Worker
    holds ``_node`` (the screen or widget that started it) and ``_work``. The
    2026-09-27 audit measured 6 of 10 departed PersonasScreens retained this
    way (~14 MB each); the ceiling is the pool size, and every
    ``thread=True`` worker is exposed, not one call site.

    So the fix sits where every thread worker routes through, the default
    executor: :class:`FreshContextExecutor` runs each job in a new, empty
    context -- what a job on a freshly started thread sees anyway -- and
    whatever the job sets is dropped when it returns. ``asyncio.to_thread``
    is unaffected: it already submits a ``Context.run`` partial carrying the
    caller's copied context. ``Load`` is the first event an App dispatches on
    its running loop, before any screen can start a worker -- or a timer, so
    it also installs the Windows timer sleep that keeps timers off this pool,
    and first of all asks Windows not to power-throttle the process.
    """

    def on_load(self) -> None:
        """Install :class:`FreshContextExecutor` as the running loop's default executor.

        An installed one is kept. A pool it replaces is shut down: the loop's
        final ``shutdown_default_executor`` joins only the current default, so
        a host's, a test fixture's or an earlier app's pool would otherwise
        keep its threads (Qodo, #2897).
        """
        opt_out_of_windows_power_throttling()
        install_windows_timer_sleep()
        loop = asyncio.get_running_loop()
        previous = getattr(loop, "_default_executor", None)
        if isinstance(previous, FreshContextExecutor):
            return
        # "asyncio" keeps asyncio's own thread names (asyncio_0, ...), which
        # the boot thread census allowlists.
        loop.set_default_executor(FreshContextExecutor(thread_name_prefix="asyncio"))
        if previous is not None:
            previous.shutdown(wait=False)


#: What counts as the user acting: typing, clicking, scrolling or pasting.
_USER_INPUT = (events.InputEvent, events.Paste)


class UserInputTap:
    """App mixin: stamp each user input for the idle heap re-freeze (TASK-33620.15.3).

    The re-freeze (ADR-198 amendment) must never land while the user types.
    Every input event reaches the app twice: when the driver posts it to the
    app's queue, and when ``App.on_event`` dispatches it to a screen or
    modal. Both stamp. A refreezer timer can fire between the two, while the
    key waits in the queue, so dispatch alone would miss it (TASK-33620.15.10).
    """

    def post_message(self, message: Message) -> bool:
        if isinstance(message, _USER_INPUT):
            note_user_input()
        return super().post_message(message)  # type: ignore[misc]

    async def on_event(self, event: events.Event) -> None:
        if isinstance(event, _USER_INPUT):
            note_user_input()
        await super().on_event(event)  # type: ignore[misc]


class _TerminalOutput:
    """A driver's output file that outlives its terminal (TASK-48440).

    Textual 8.2.8's writer thread ends at its first failed write. Nothing then
    empties its queue (30 entries), and the app blocks for good as soon as that
    is full. After a dropped SSH connection it is full already, so a quit never
    got as far as ``on_unmount``. Here the output goes to ``os.devnull`` from
    the first write that says the terminal is gone. It is the descriptor that
    moves, stderr's, so that the quit's own messages there succeed too.
    """

    def __init__(self, file: Any) -> None:
        self._file = file
        self.fileno = file.fileno

    def write(self, text: str) -> None:
        self._until_gone(self._file.write, text)

    def flush(self) -> None:
        self._until_gone(self._file.flush)

    def _until_gone(self, output: Callable[..., Any], *args: str) -> None:
        try:
            output(*args)
        except OSError as error:
            if error.errno != errno.EIO:
                raise
            null = os.open(os.devnull, os.O_WRONLY)
            os.dup2(null, self.fileno())
            os.close(null)


class DetachedFocusGuard:
    """App mixin: a dead ``focused`` must not swallow the next key (TASK-34000.26).

    ``App.on_event`` forwards every non-priority key to ``self.focused``
    (textual/app.py:4137 in 8.2.8). If that widget was removed after a focus
    write landed on it mid-prune, the key goes to a closed message pump: F1,
    Ctrl+P, Tab and the screen's own bindings all die until a mouse click
    (review finding S-10, ``verify/nl-v-s-10/textual-dead-focus-mechanism.out``).
    The screen-side refusal (``BaseAppScreen.set_focus``) closes the writes
    this app makes; this guard closes any route, Textual's own included: the
    dead focus is cleared and the SAME key is forwarded to the screen, so Tab
    moves, F1 opens help and Ctrl+P opens the palette. Nothing is re-focused
    here on purpose: a key that found a corpse must never be delivered to a
    widget the user did not choose (Enter would press it).

    A strict no-op whenever ``focused`` is ``None`` or attached. The check is
    one ``_pruning`` read plus ``is_attached``, which walks the ancestor chain
    (O(depth): about 2 us per key at depth 30, a few percent of key dispatch)
    and touches nothing else. Skipped once the app is exiting: Textual's
    ``is_attached`` answers False for every node after ``App.exit()``, which
    would otherwise log a false "removed widget" warning per key during
    shutdown (fix round 1, M-1).
    ``_pruning`` is private Textual state -- listed with its other readers in
    ``lessons-textual.md`` (TASK-23025 entry).
    """

    async def on_event(self, event: events.Event) -> None:
        if (
            isinstance(event, events.Key)
            and not event.is_forwarded
            # M-1: after ``App.exit()`` every node reads as detached.
            and not getattr(self, "_exit", False)
        ):
            try:
                focused = self.focused  # type: ignore[attr-defined]
                dead = focused is not None and (
                    getattr(focused, "_pruning", False) or not focused.is_attached
                )
            except Exception:  # noqa: BLE001 - never let a guard break input
                focused, dead = None, False
            if dead:
                # The widget id or class name only -- never the key: a healed
                # press can be a typed character, and this line persists.
                logger.warning(
                    "Keyboard focus was on a removed widget ({}); cleared so the "
                    "key reaches the screen (TASK-34000.26).",
                    getattr(focused, "id", None) or type(focused).__name__,
                )
                try:
                    # The BASE method on purpose: a screen's own ``set_focus``
                    # override must not be able to refuse the ``None`` write.
                    Screen.set_focus(self.screen, None)  # type: ignore[attr-defined]
                except Exception:  # noqa: BLE001
                    logger.debug("Clearing a dead focus failed.", exc_info=True)
        await super().on_event(event)  # type: ignore[misc]


def _is_removed(widget: Widget) -> bool:
    """Whether ``widget`` has left the DOM or is leaving it.

    ``_pruning`` is private Textual state -- listed with its other readers in
    ``lessons-textual-archive.md`` (TASK-23025 entry).
    """
    return widget._pruning or not widget.is_attached


def _control_key(control: Widget) -> tuple[Any, ...] | None:
    """What a control has in common with its replacement, and with nothing else.

    A DOM id is not enough: a list row's is only its place in the list. Such a
    control must carry its record as text (``note_id``, or ``name``), so every
    public text attribute counts; Textual itself sets none on buttons, inputs
    and statics. The label counts because one id can have two meanings:
    "Select" becomes "Done", and a folder's arrow says whether a click opens or
    closes it. Digits do not count, neither in the id nor in the label: there
    they are the row's place, a count or a note's age.

    Args:
        control: A control, also a removed one.

    Returns:
        The key, or ``None`` if the control cannot be told from its neighbours.
    """
    record = {
        name: value
        for name, value in vars(control).items()
        if isinstance(value, str) and not name.startswith("_")
    }
    if not record and not control.name and re.search(r"^$|\d", control.id or ""):
        return None
    text = re.sub(r"\d+", "", f"{control.id} {getattr(control, 'label', '')}")
    return type(control), control.name, control.disabled, text, record


class _Press(NamedTuple):
    """A mouse press, as the user made it."""

    #: What it hit. Once the press has been sent on: the control that got it.
    control: Widget
    #: Where the user saw that.
    seen: Region
    #: The widget around it that sets ``RECOMPOSE_KEEPS_CLICKS``, if any.
    owner: Widget | None

    def rebuild_is_due(self) -> bool:
        """Whether ``owner`` has been asked to rebuild and has not begun yet."""
        return getattr(self.owner, "_recompose_required", False)

    def control_now(self) -> Widget | None:
        """The control, or the one that has replaced it; ``None`` if it is gone."""
        if not _is_removed(self.control):
            return self.control
        if self.owner is None:
            return None
        key = _control_key(self.control)
        found = [
            widget
            for widget in self.owner.query(type(self.control))
            if key and not _is_removed(widget) and _control_key(widget) == key
        ]
        return found[0] if len(found) == 1 else None


class RepaintClickGuard:
    """App mixin: a click during a repaint reaches its control (TASK-49936).

    ``Widget.recompose`` removes a widget's children and mounts new ones. Until
    those are laid out the screen shows the old ones, and Textual still finds
    them under the mouse. A press then goes to a removed widget and is lost.
    A press before the repaint and its release after it hit two widgets, and
    Textual makes no ``Click`` of that. And a button that is removed before it
    has handled its ``Click`` ignores it.

    So the press, or the release, waits here for the new layout. Then it goes
    to the control that replaced the one it was aimed at (:func:`_control_key`),
    also if that has moved. If there is none, the click is dropped: what is
    under the mouse now is not what the user clicked.

    All input that comes in meanwhile waits behind it, or a key typed after the
    click would overtake it. Clicks among it were made on the old screen as
    well, so they too go to what they were aimed at, or nowhere.

    A click only starts to wait on a widget that sets ``RECOMPOSE_KEEPS_CLICKS``
    (``RecomposeCaptureGuard``). On all others ``TextSelectionCrashGuard`` still
    drops the press that would crash. Not kept either: a turn of the wheel and a
    press on a scrollbar, and a click on a control whose text has changed in
    more than its digits.

    Comes before the other guards: they look at an event as it is acted on.
    """

    #: How many frames clicks wait for a new layout, all together: about 2 s,
    #: more if the app is busy.
    _CLICK_FRAMES = 120

    #: The last press; of the input that waits, only until its release.
    _press: _Press | None = None
    #: How far that press was moved, to follow its control.
    _moved = Offset()
    #: The input that waits, each press with what it hit when it came in.
    _held_input: list[tuple[events.Event, _Press | None]] | None = None
    _frames_left = 0

    @property
    def click_waits(self) -> bool:
        """Whether a press waits. A key that waits for a repaint too was typed before
        it, and must not follow it (``key_waits_for_notes_repaint``)."""
        held = self._held_input or ()
        return any(isinstance(event, events.MouseDown) for event, _ in held)

    async def on_event(self, event: events.Event) -> None:
        if not isinstance(event, _USER_INPUT) or event.is_forwarded:
            await super().on_event(event)  # type: ignore[misc]
            return
        press = self._press_of(event)
        if self._held_input is not None:
            self._held_input.append((event, press))
            return
        if isinstance(event, events.MouseDown):
            self._press = press
        if self._would_be_lost(event):
            self._held_input = [(event, press)]
            self._frames_left = self._CLICK_FRAMES
            await self._send_held_input()
        else:
            await super().on_event(event)  # type: ignore[misc]

    def _press_of(self, event: events.Event) -> _Press | None:
        if not isinstance(event, events.MouseDown):
            return None
        under = list(self.screen.get_widgets_at(event.x, event.y))  # type: ignore[attr-defined]
        if not under:
            return None
        control, seen = under[0]
        owners = (w for w, _ in under if getattr(w, "RECOMPOSE_KEEPS_CLICKS", False))
        return _Press(control, seen, next(owners, None))

    def _would_be_lost(self, event: events.Event) -> bool:
        """Whether this is a press on a control that a rebuild has removed or is
        about to remove, or the release of one."""
        press = self._press
        return (
            isinstance(event, (events.MouseDown, events.MouseUp))
            and press is not None
            and press.owner is not None
            and (_is_removed(press.control) or press.rebuild_is_due())
        )

    async def _send_held_input(self) -> None:
        """Send on the input that waits, in order, as far as that goes by now.

        A frame passes before and after each press and each release. Widgets
        take their messages from queues of their own. Without the frame after,
        a key could overtake the click before it, and an input would take hold
        of the mouse too late for a drag. Without the one before, Backspace,
        which Textual looks up only once it has come up to the app, would act
        where the next click has put focus.
        """
        sent = False
        while self._held_input and self.is_running:  # type: ignore[attr-defined]
            event, press = self._held_input[0]
            is_press = isinstance(event, events.MouseDown)
            is_release = isinstance(event, events.MouseUp)
            if is_press:
                self._press = press
            elif is_release and self._mouse_down_widget is None:
                self._press = None  # dropped, or ``Widget.suppress_click``
            if (is_press or is_release) and (sent or not self._aim(event)):
                break
            del self._held_input[0]
            if is_press and self._press is None:
                continue  # its control is gone
            if self._moved and isinstance(event, events.MouseEvent):
                event = type(event)(
                    event.widget,
                    event.x + self._moved.x,
                    event.y + self._moved.y,
                    event.delta_x,
                    event.delta_y,
                    event.button,
                    event.shift,
                    event.meta,
                    event.ctrl,
                )
            await super().on_event(event)  # type: ignore[misc]
            sent = True
            if is_release:
                self._press, self._moved = None, Offset()
            if is_press or is_release:
                break
        else:
            self._held_input = None
            return
        self.set_timer(1 / 60, self._send_held_input)  # type: ignore[attr-defined]

    def _aim(self, event: events.MouseEvent) -> bool:
        """Find where the control of a waiting press or release is now.

        Sets ``_press`` and ``_moved`` to that: to nothing if the control is gone.

        Returns:
            ``False`` if only the next layout will tell.
        """
        press = self._press
        if press and press.rebuild_is_due() and self._frames_left > 0:
            self._frames_left -= 1
            return False
        control = press.control_now() if press else None
        moved, there = Offset(), False
        if press and control is not None:
            moved = control.region.offset - press.seen.offset
            there = self._widget_at(event.screen_offset + moved) is control
        # The release of a control that moved would still come in at its old
        # place, so it goes with the press.
        waiting = (each for each, _ in self._held_input or ())
        whole = not moved or any(isinstance(each, events.MouseUp) for each in waiting)
        if not (there and whole):
            under = self._widget_at(event.screen_offset)
            laid_out = under is not None and not _is_removed(under)
            if press and self._frames_left > 0 and (there or not laid_out):
                self._frames_left -= 1
                return False
            control, moved = None, Offset()
        # Textual makes a ``Click`` if the release is on this widget.
        self._mouse_down_widget = control
        self._moved = moved
        self._press = None
        # ``is not None``: a widget may count as false, an empty ``ListView`` does.
        if press and control is not None:
            self._press = press._replace(control=control)
        return True

    def _widget_at(self, point: Offset) -> Widget | None:
        try:
            return self.screen.get_widget_at(*point)[0]  # type: ignore[attr-defined]
        except NoWidget:
            return None


class EagerTaskFactoryRunTestGuard:
    """App mixin: align ``App.run_test()`` with ``App.run_async()``'s eager task factory.

    Textual 8.x installs ``asyncio.eager_task_factory`` inside ``App.run_async``
    but leaves the stock lazy factory in ``App.run_test`` (TASK-38948 /
    TASK-45709). Composing this mixin into ``TextualAppGuards`` closes that
    divergence by default while preserving explicit ``eager_task_factory=False``,
    caller-installed custom factories, and ``eager_task_factory_loop("lazy")``.
    """

    @asynccontextmanager
    async def run_test(
        self,
        *,
        eager_task_factory: bool | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[Any]:
        """Run ``App.run_test`` with opt-in ``asyncio.eager_task_factory`` parity.

        Args:
            eager_task_factory: ``True`` installs ``asyncio.eager_task_factory``
                (matching ``App.run_async()``), ``False`` forces stock lazy
                creation (``None`` factory), and ``None`` (default) follows any
                active :func:`eager_task_factory_loop` override or preserves
                the running loop's existing factory so legacy ``run_test()``
                suites are not perturbed globally.
            **kwargs: Forwarded unchanged to ``super().run_test(**kwargs)``.
        """
        loop = asyncio.get_running_loop()
        previous = loop.get_task_factory()
        changed = False
        eager_factory = getattr(asyncio, "eager_task_factory", None)
        if eager_task_factory is True:
            if eager_factory is not None:
                loop.set_task_factory(eager_factory)
                changed = True
        elif eager_task_factory is False:
            loop.set_task_factory(None)
            changed = True
        elif eager_task_factory is None:
            override = _TASK_FACTORY_OVERRIDE_MODE.get()
            if override == "eager" and eager_factory is not None:
                if previous is not eager_factory:
                    loop.set_task_factory(eager_factory)
                    changed = True
            elif override == "lazy":
                if previous is not None:
                    loop.set_task_factory(None)
                    changed = True
        else:
            raise TypeError(
                f"eager_task_factory must be bool or None, got {eager_task_factory!r}"
            )

        try:
            async with cast(Any, super()).run_test(**kwargs) as pilot:
                yield pilot
        finally:
            if changed:
                loop.set_task_factory(previous)


class TextualAppGuards(
    EagerTaskFactoryRunTestGuard,
    RepaintClickGuard,
    DetachedFocusGuard,
    TextSelectionCrashGuard,
    UserInputTap,
    ThreadWorkerContextGuard,
):
    """Every guard in this module; add BEFORE ``App`` in the base list."""

    @property
    def clipboard_revision(self) -> int:
        """Return the revision of the latest in-app clipboard write intent."""
        return getattr(self, "_clipboard_revision", 0)

    def copy_to_clipboard(self, text: str) -> None:
        """Copy text and invalidate earlier asynchronous clipboard requests.

        Args:
            text: Text to send through the existing clipboard transport.
        """
        self._clipboard_revision = self.clipboard_revision + 1
        super().copy_to_clipboard(text)  # type: ignore[misc]

    def get_driver_class(self) -> type[Driver]:
        """Adapt the platform's own driver while preserving custom drivers.

        Returns:
            The upstream driver, its adapter that outlives the terminal
            (POSIX), or its native resize adapter (Windows).
        """
        driver_class = super().get_driver_class()  # type: ignore[misc]
        if constants.DRIVER is not None:
            return driver_class
        if sys.platform != "win32":
            from textual.drivers.linux_driver import LinuxDriver

            if driver_class is not LinuxDriver:
                return driver_class

            class OutliveTerminalDriver(LinuxDriver):
                def __init__(self, *args: Any, **kwargs: Any) -> None:
                    super().__init__(*args, **kwargs)
                    self._file: Any = _TerminalOutput(self._file)

                def _sigcont_application(self, *args: Any) -> None:
                    # Linux sends SIGCONT with a terminal's SIGHUP, and upstream
                    # starts its output and input threads again. In a quit that
                    # leaves a thread nobody stops, or fails for want of a loop.
                    # Only an app that SIGTSTP stopped needs them, to quit.
                    if self._must_signal_resume or not termination_requested():
                        super()._sigcont_application(*args)

            return OutliveTerminalDriver

        from textual.drivers import win32
        from textual.drivers.windows_driver import WindowsDriver

        if driver_class is not WindowsDriver:
            return driver_class

        class WindowsResizeDriver(WindowsDriver):
            def start_application_mode(self) -> None:
                # Textual 8.2.8 clears ENABLE_WINDOW_INPUT while enabling VT
                # input, then waits for the resize records that flag admits.
                # Reapply after EVERY start (including resume). Upstream close
                # still owns restoration of the original console modes.
                super().start_application_mode()
                win32.set_console_mode(
                    sys.__stdin__,
                    win32.get_console_mode(sys.__stdin__) | win32.ENABLE_WINDOW_INPUT,
                )

        return WindowsResizeDriver
