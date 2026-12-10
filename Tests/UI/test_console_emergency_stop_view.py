"""TASK-33620.1 review follow-ups: the Console's cached emergency-stop view.

``emergency_stop_hold`` keeps one copy of the stop on the screen. These tests
pin the view against the real stop file (the production reader and writer,
in a temporary directory) and a stand-in screen, without mounting the app:

* an arrival read that started before this Console's own write must not
  overwrite the newer state when it lands;
* a send that would take the received-intent fast path before the arrival
  read landed must not resolve the stop path (a guarded config read) on the
  UI loop.
"""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_chatbook.emergency_stop import (
    EmergencyStopState,
    read_emergency_stop,
    set_emergency_stop,
)
from tldw_chatbook.UI.Console_Modules import emergency_stop_hold

# ``Tests/UI/conftest.py`` imports the app (a guarded config read) for every
# test here; the per-test profile redirect fails that admission closed. Each
# test writes only under ``tmp_path`` (``Tests/conftest.py``
# ``bootstrap_profile``).
pytestmark = pytest.mark.bootstrap_profile


class _Screen:
    """The attributes ``emergency_stop_hold`` reads on the Console screen."""

    _console_emergency_stop_copy = ""
    is_mounted = True

    def __init__(self) -> None:
        self.notices: list[str] = []
        self.app_instance = SimpleNamespace(
            notify=lambda message, **_kwargs: self.notices.append(str(message))
        )
        self.drafts_cleared = 0

    def _clear_console_composer_draft(self) -> None:
        self.drafts_cleared += 1

    def _console_composer_or_none(self):
        return None

    def _sync_console_control_bar(self) -> None:
        """The repaint every changed view triggers (a no-op here)."""


async def _wait_for(event: threading.Event) -> None:
    for _ in range(200):
        if event.is_set():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("the arrival read never started")


@pytest.mark.asyncio
@pytest.mark.parametrize("stale_read_active", [True, False])
async def test_an_arrival_read_older_than_a_write_does_not_overwrite_it(
    tmp_path: Path, monkeypatch, stale_read_active: bool
) -> None:
    """The arrival read and a write each record their result when they return.

    The read here starts first and returns last, carrying the state it saw
    before the write: the hold must not come back after a Clear, nor vanish
    after a fresh stop.
    """
    path = tmp_path / "emergency_stop.json"
    if stale_read_active:
        set_emergency_stop(path, reason="before the clear")
    started = threading.Event()
    proceed = threading.Event()

    def slow_read() -> tuple[Path, EmergencyStopState]:
        state = read_emergency_stop(path)
        started.set()
        proceed.wait(5)
        return path, state

    monkeypatch.setattr(emergency_stop_hold, "_read_default_stop", slow_read)
    screen = _Screen()
    screen._console_emergency_stop_path = path
    arrival = asyncio.create_task(emergency_stop_hold.refresh(screen))
    await _wait_for(started)
    if stale_read_active:
        screen._console_emergency_stop_copy = emergency_stop_hold.HELD_COPY
        await emergency_stop_hold.clear_from_strip(screen)
    else:
        await emergency_stop_hold.run_command(screen, SimpleNamespace(args="freeze"))
    proceed.set()
    await arrival

    assert read_emergency_stop(path).active is not stale_read_active
    expected = "" if stale_read_active else emergency_stop_hold.HELD_COPY
    assert (
        screen._console_emergency_stop_copy == expected
    ), "an arrival read that started before the write overwrote its state"


def test_an_unknown_stop_path_is_not_resolved_on_the_ui_loop(
    tmp_path: Path, monkeypatch
) -> None:
    """Before the arrival read lands the send leaves the fast path instead.

    Resolving the default path is a guarded config read (measured at up to
    98 ms in TASK-33620.15.24); the dispatch path reads the stop itself.
    """
    resolved: list[Path] = []

    def resolve() -> Path:
        resolved.append(tmp_path / "emergency_stop.json")
        return resolved[-1]

    # The hold module resolves through the stop module (one shared path).
    from tldw_chatbook import emergency_stop

    monkeypatch.setattr(emergency_stop, "default_emergency_stop_path", resolve)
    screen = _Screen()

    assert emergency_stop_hold.received_send_held(screen) is True
    assert resolved == [], "the stop path was resolved on the UI loop"


async def test_a_write_after_a_data_folder_move_lands_where_the_readers_read(
    tmp_path: Path, monkeypatch
) -> None:
    """TASK-33620.1.12: the Console writer and every reader share one path.

    The screen pinned the stop's path at arrival. After a config change moves
    the data folder, the readers resolve the new location; a write to the
    pinned path would set a stop no reader sees.
    """
    from tldw_chatbook import config, emergency_stop

    old, new = tmp_path / "old.json", tmp_path / "new.json"
    current = {"path": old}
    monkeypatch.setattr(
        emergency_stop, "default_emergency_stop_path", lambda: current["path"]
    )
    screen = _Screen()
    screen._console_emergency_stop_path = old  # pinned at arrival
    current["path"] = new
    monkeypatch.setattr(config, "_CONFIG_GENERATION", config._CONFIG_GENERATION + 1)

    assert await emergency_stop_hold._write_off_loop(
        screen, EmergencyStopState(active=True, reason="after the move")
    )

    assert emergency_stop.current_emergency_stop().reason == "after the move"
    assert not old.exists(), "the write went to the pinned arrival path"
    assert screen._console_emergency_stop_path == new


async def test_clearing_the_stop_resumes_the_automatic_turns_it_held(
    tmp_path: Path,
) -> None:
    """TASK-33620.1.1: the Console's held-to-clear transition resumes them.

    Queued prompts the stop paused drain again and a waiting wake is retried;
    setting the stop, or a view that stays clear, resumes nothing.
    """
    resumed: list[str] = []

    class _Queue:
        async def resume_after_emergency_stop(self):
            resumed.append("queue")

    class _Wake:
        def retry_soon(self):
            resumed.append("wake")

    screen = _Screen()
    screen._console_chat_controller = SimpleNamespace(
        prompt_queue_coordinator=_Queue(), fleet_wake=_Wake()
    )
    path = tmp_path / "stop.json"

    emergency_stop_hold.note_state(screen, path, EmergencyStopState(active=False))
    emergency_stop_hold.note_state(screen, path, EmergencyStopState(active=True))
    await asyncio.sleep(0)
    assert resumed == [], "setting the stop resumed held work"

    emergency_stop_hold.note_state(screen, path, EmergencyStopState(active=False))
    for _ in range(5):
        await asyncio.sleep(0)
    assert resumed == ["queue", "wake"]

    emergency_stop_hold.note_state(screen, path, EmergencyStopState(active=False))
    for _ in range(5):
        await asyncio.sleep(0)
    assert resumed == ["queue", "wake"], "a view that stayed clear resumed again"


def _resume_spies(screen) -> list[str]:
    resumed: list[str] = []

    class _Queue:
        async def resume_after_emergency_stop(self):
            resumed.append("queue")

    class _Wake:
        def retry_soon(self):
            resumed.append("wake")

    screen._console_chat_controller = SimpleNamespace(
        prompt_queue_coordinator=_Queue(), fleet_wake=_Wake()
    )
    return resumed


async def _until(predicate, seconds: float = 3.0) -> bool:
    for _ in range(int(seconds / 0.01)):
        if predicate():
            return True
        await asyncio.sleep(0.01)
    return predicate()


@pytest.mark.parametrize("how", ["cleared", "deleted"])
async def test_a_stop_cleared_elsewhere_resumes_held_work_without_user_action(
    monkeypatch, how
) -> None:
    """TASK-33620.1.1: another instance clears the stop, or the file is deleted
    by hand. While the view says held, the file is re-read off the UI loop
    every few seconds, so the held-to-clear transition fires by itself."""
    from tldw_chatbook import emergency_stop

    monkeypatch.setattr(emergency_stop_hold, "HELD_POLL_SECONDS", 0.02)
    path = emergency_stop.default_emergency_stop_path()
    set_emergency_stop(path, reason="held here")
    screen = _Screen()
    resumed = _resume_spies(screen)
    emergency_stop_hold.note_state(screen, path, read_emergency_stop(path))
    assert emergency_stop_hold.held(screen)

    if how == "cleared":
        emergency_stop.clear_emergency_stop(path)  # another instance
    else:
        path.unlink()

    assert await _until(lambda: resumed == ["queue", "wake"]), resumed
    assert not emergency_stop_hold.held(screen)


async def test_the_held_poll_reads_only_while_held_and_stops_on_unmount(
    monkeypatch,
) -> None:
    from tldw_chatbook import emergency_stop

    monkeypatch.setattr(emergency_stop_hold, "HELD_POLL_SECONDS", 0.02)
    reads: list[int] = []
    original = emergency_stop_hold._read_default_stop

    def counted():
        reads.append(1)
        return original()

    monkeypatch.setattr(emergency_stop_hold, "_read_default_stop", counted)
    path = emergency_stop.default_emergency_stop_path()
    screen = _Screen()

    # Not held: nothing polls.
    emergency_stop_hold.note_state(screen, path, EmergencyStopState(active=False))
    await asyncio.sleep(0.15)
    assert reads == [], "the stop was polled while the view said clear"

    # Held: it polls.
    set_emergency_stop(path, reason="held")
    emergency_stop_hold.note_state(screen, path, read_emergency_stop(path))
    assert await _until(lambda: len(reads) >= 2)

    # Cleared elsewhere: it notices, then stops.
    emergency_stop.clear_emergency_stop(path)
    assert await _until(lambda: not emergency_stop_hold.held(screen))
    await asyncio.sleep(0.06)
    settled = len(reads)
    await asyncio.sleep(0.15)
    assert len(reads) == settled, "the stop was polled after the view cleared"

    # Held again, then unmounted: it stops.
    set_emergency_stop(path, reason="held again")
    emergency_stop_hold.note_state(screen, path, read_emergency_stop(path))
    assert await _until(lambda: len(reads) >= settled + 2)
    screen.is_mounted = False
    await asyncio.sleep(0.06)
    settled = len(reads)
    await asyncio.sleep(0.15)
    assert len(reads) == settled, "the stop was polled after unmount"


async def test_the_held_poll_survives_a_failed_read_and_keeps_polling(
    monkeypatch,
) -> None:
    """An exception from a poll step is logged (its type only, once while it
    repeats) and the poll goes on: it still notices a stop cleared elsewhere."""
    from loguru import logger

    from tldw_chatbook import emergency_stop

    monkeypatch.setattr(emergency_stop_hold, "HELD_POLL_SECONDS", 0.02)
    path = emergency_stop.default_emergency_stop_path()
    set_emergency_stop(path, reason="held here")
    screen = _Screen()
    resumed = _resume_spies(screen)
    original = emergency_stop_hold.refresh
    calls: list[int] = []

    async def failing_once(target):
        calls.append(1)
        if len(calls) <= 3:
            raise RuntimeError("private detail /Users/someone/data")
        return await original(target)

    monkeypatch.setattr(emergency_stop_hold, "refresh", failing_once)
    lines: list[str] = []
    sink = logger.add(lambda message: lines.append(str(message)), level="DEBUG")
    try:
        emergency_stop_hold.note_state(screen, path, read_emergency_stop(path))
        assert await _until(lambda: len(calls) >= 4), "the poll died"
        emergency_stop.clear_emergency_stop(path)
        assert await _until(lambda: resumed == ["queue", "wake"]), resumed
    finally:
        logger.remove(sink)

    failed = [line for line in lines if "emergency-stop poll" in line]
    assert len(failed) == 1 and "RuntimeError" in failed[0]
    assert "private detail" not in failed[0]
