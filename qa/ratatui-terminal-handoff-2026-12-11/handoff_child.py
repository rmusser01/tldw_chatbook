"""Child side of the terminal-handoff spike: a mixin for a Textual App.

The app connects to the shell's control channel, suspends its driver, and
resumes when the shell asks for the legacy UI.

Environment:
    HANDOFF_ADDR   host:port of the shell's control channel
    HANDOFF_TOKEN  per-launch secret
    HANDOFF_GUARD  none | batch | driver | both  (how repaints are held back while hidden)
    HANDOFF_QUIT   resume | direct               (how a quit while hidden is done)
    HANDOFF_SWALLOW  1 = drop keys that arrive after the driver was suspended
    HANDOFF_WINRESIZE  1 = apply the TASK-40260 resize fix here (the minimal child only)
    HANDOFF_CHILD_LOG  JSON-lines log path
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import sys
import threading
import time
import traceback

import textual
from textual import events
from textual.app import SuspendNotSupported

GUARD = os.environ.get("HANDOFF_GUARD", "both")  # "none" freezes the app: see README
QUIT_MODE = os.environ.get("HANDOFF_QUIT", "resume")
ADDR = os.environ.get("HANDOFF_ADDR", "")
TOKEN = os.environ.get("HANDOFF_TOKEN", "")
LOG_PATH = os.environ.get("HANDOFF_CHILD_LOG")
RESIZE_ON_RESUME = os.environ.get("HANDOFF_RESIZE_ON_RESUME", "0") == "1"
WINRESIZE = os.environ.get("HANDOFF_WINRESIZE", "1") == "1"
SWALLOW = os.environ.get("HANDOFF_SWALLOW", "0") == "1"

_log_lock = threading.Lock()


def log(**record: object) -> None:
    if not LOG_PATH:
        return
    record["t"] = time.time_ns()
    with _log_lock, open(LOG_PATH, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def _rss_mb() -> float | None:
    try:
        import psutil

        return round(psutil.Process().memory_info().rss / 1e6, 1)
    except Exception:  # noqa: BLE001 - optional evidence only
        return None


class HandoffMixin:
    """Add BEFORE the App class in the base list. Bind a key to ``to_shell``."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self._n = 0
        self._handoff_suspended = False
        self._hold_running = False
        self._show = asyncio.Event()
        self._quit_requested = False
        self._keys = 0
        self._keys_while_suspended = 0
        self._swallowed = 0
        self._resizes = 0
        self._mouse = 0
        self._suspended_writes = 0
        self._dropped_writes = 0
        self._hidden_count = 0
        self._after_refresh_while_hidden = 0
        self._t_hide_req = 0
        self._last_tick = time.monotonic()
        self._max_gap_ms = 0.0
        self._heartbeat = time.monotonic()
        self._channel_writer: asyncio.StreamWriter | None = None

    # -- driver: count (and, by guard, drop) writes made while suspended
    def get_driver_class(self):  # type: ignore[no-untyped-def]
        base = super().get_driver_class()  # type: ignore[misc]
        app = self

        class CountingDriver(base):  # type: ignore[misc, valid-type]
            def write(self, data: str) -> None:
                if app._handoff_suspended:
                    app._suspended_writes += 1
                    if GUARD in ("driver", "both"):
                        app._dropped_writes += 1
                        return
                super().write(data)

            def start_application_mode(self) -> None:
                super().start_application_mode()
                if sys.platform == "win32" and WINRESIZE:
                    # Same fix the real app applies (TASK-40260): Textual 8.2.8
                    # drops ENABLE_WINDOW_INPUT, so resizes are never reported.
                    from textual.drivers import win32

                    win32.set_console_mode(
                        sys.__stdin__,
                        win32.get_console_mode(sys.__stdin__) | win32.ENABLE_WINDOW_INPUT,
                    )

        return CountingDriver

    def handoff_start(self) -> None:
        """Call from on_mount."""
        self.run_worker(self._channel(), group="channel", exit_on_error=False)  # type: ignore[attr-defined]
        threading.Thread(target=self._watchdog, daemon=True, name="spike-watchdog").start()

    def handoff_beat(self) -> int:
        """Call from the app's ticker; returns the tick number."""
        now = time.monotonic()
        gap_ms = (now - self._last_tick) * 1000.0
        self._last_tick = now
        self._heartbeat = now
        if self._n > 5:
            self._max_gap_ms = max(self._max_gap_ms, gap_ms)
        self._n += 1
        if self._handoff_suspended:
            # Does work chained on "after the next refresh" still run while hidden?
            self.call_after_refresh(self._count_after_refresh)  # type: ignore[attr-defined]
        if self._n % 5 == 0:
            self._send(event="tick", **self._stats())
            log(kind="stats", **self._stats())
        return self._n

    def _count_after_refresh(self) -> None:
        if self._handoff_suspended:
            self._after_refresh_while_hidden += 1

    def _stats(self) -> dict[str, object]:
        queue_depth = -1
        writer = getattr(self._driver, "_writer_thread", None)  # type: ignore[attr-defined]
        if writer is not None:
            queue_depth = writer._queue.qsize()
        size = self.size  # type: ignore[attr-defined]
        return {
            "n": self._n,
            "suspended": self._handoff_suspended,
            "keys": self._keys,
            "keys_while_suspended": self._keys_while_suspended,
            "swallowed": self._swallowed,
            "resizes": self._resizes,
            "mouse": self._mouse,
            "size": [size.width, size.height],
            "suspended_writes": self._suspended_writes,
            "dropped_writes": self._dropped_writes,
            "writer_queue": queue_depth,
            "hidden_count": self._hidden_count,
            "after_refresh_while_hidden": self._after_refresh_while_hidden,
            "max_gap_ms": round(self._max_gap_ms, 1),
            "rss_mb": _rss_mb(),
            # Which widget has the keyboard: lets a driver find a control by Tab.
            "focus": getattr(getattr(self, "focused", None), "id", None),
        }

    def _watchdog(self) -> None:
        """Dump the UI thread's stack once if the event loop stops ticking."""
        main_id = threading.main_thread().ident
        reported = False
        while True:
            time.sleep(0.25)
            stalled = time.monotonic() - self._heartbeat
            if stalled > 1.5 and not reported and self._n > 5:
                reported = True
                frame = sys._current_frames().get(main_id)
                stack = "".join(traceback.format_stack(frame)) if frame else "?"
                log(kind="loop_stalled", stalled_s=round(stalled, 2), stack=stack, n=self._n)

    # -- input accounting
    async def on_event(self, event: events.Event) -> None:
        if isinstance(event, events.Key) and not event.is_forwarded:
            # Count each press once (it comes back here when it bubbles).
            self._keys += 1
            if self._handoff_suspended:
                # Read by Textual's input thread before it stopped, delivered
                # after the driver was suspended: the user cannot see this UI.
                self._keys_while_suspended += 1
                if SWALLOW:
                    self._swallowed += 1
                    return
        elif isinstance(event, events.Resize):
            self._resizes += 1
        elif isinstance(event, events.MouseEvent) and not event.is_forwarded:
            self._mouse += 1
        await super().on_event(event)  # type: ignore[misc]

    # -- control channel
    def _send(self, **message: object) -> None:
        writer = self._channel_writer
        if writer is None or writer.is_closing():
            return
        writer.write((json.dumps(message) + "\n").encode("utf-8"))

    async def _channel(self) -> None:
        host, port = ADDR.rsplit(":", 1)
        reader, writer = await asyncio.open_connection(host, int(port))
        self._channel_writer = writer
        driver_bases = [cls.__name__ for cls in type(self._driver).__mro__[1:3]]  # type: ignore[attr-defined]
        self._send(event="hello", token=TOKEN, pid=os.getpid(), guard=GUARD,
                   quit_mode=QUIT_MODE, textual=textual.__version__,
                   driver="/".join(driver_bases), app=type(self).__name__)
        self._begin_hide("boot")
        while True:
            line = await reader.readline()
            if not line:
                break
            message = json.loads(line)
            command = message.get("cmd")
            if command == "show":
                self._show.set()
            elif command == "hide":
                self._begin_hide("shell")
            elif command == "report":
                self._send(event="report", **self._stats())
            elif command == "quit":
                self._quit()
        self._quit()

    def _quit(self) -> None:
        log(kind="quit", suspended=self._handoff_suspended, mode=QUIT_MODE)
        if self._handoff_suspended and QUIT_MODE == "resume":
            self._quit_requested = True
            self._show.set()
            return
        self.exit()  # type: ignore[attr-defined]

    def action_to_shell(self) -> None:
        self._begin_hide("key")

    def _begin_hide(self, reason: str) -> None:
        if self._hold_running:
            return
        self._hold_running = True
        self._t_hide_req = time.time_ns()
        self.run_worker(self._hold_hidden(reason), group="handoff", exit_on_error=False)  # type: ignore[attr-defined]

    async def _hold_hidden(self, reason: str) -> None:
        """Keep the driver suspended until the shell asks for the legacy UI."""
        self._show.clear()
        guard = (self.batch_update() if GUARD in ("batch", "both")  # type: ignore[attr-defined]
                 else contextlib.nullcontext())
        t_resume = 0
        try:
            with guard, self.suspend():  # type: ignore[attr-defined]
                self._handoff_suspended = True
                self._hidden_count += 1
                self._send(event="hidden", reason=reason, t_req=self._t_hide_req, t=time.time_ns())
                log(kind="hidden", reason=reason)
                self.handoff_hidden()
                try:
                    await self._show.wait()
                finally:
                    self._handoff_suspended = False
                    t_resume = time.time_ns()
                    if not self._quit_requested:
                        self.handoff_showing()
        except SuspendNotSupported as error:
            log(kind="suspend_not_supported", error=repr(error))
        finally:
            self._hold_running = False
        if self._quit_requested:
            self.exit()  # type: ignore[attr-defined]
            return
        if RESIZE_ON_RESUME:
            import shutil

            columns, lines = shutil.get_terminal_size()
            self.post_message(events.Resize((columns, lines), (columns, lines)))  # type: ignore[attr-defined]
        self.refresh(layout=True)  # type: ignore[attr-defined]
        self.call_after_refresh(self._announce_shown, t_resume)  # type: ignore[attr-defined]

    def handoff_hidden(self) -> None:
        """Hook: the app has just been hidden. Runs on the UI thread."""

    def handoff_showing(self) -> None:
        """Hook: the app is about to be shown again. Not called for a quit."""

    def _announce_shown(self, t_resume: int) -> None:
        self._send(event="shown", t_resume=t_resume, t=time.time_ns(), **self._stats())
        size = self.size  # type: ignore[attr-defined]
        log(kind="shown", size=[size.width, size.height])
