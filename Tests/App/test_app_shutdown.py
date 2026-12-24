"""Tests for bounded, graceful process termination (task-19561).

Two things are pinned here that the code they replaced could not do:

1. The exit watchdog is a real daemon thread that really fires, and it
   fires *after* the grace period, not instead of it. `_hard_exit` is the
   single seam that lets the test observe the decision without the test
   process being what dies.
2. The reason the three removed `thread.daemon = True` blocks were dead is
   a CPython rule, not a style opinion -- so it is asserted directly. If a
   future Python ever allowed it, this test tells us before someone
   reintroduces the pattern.
"""

from __future__ import annotations

import asyncio
import errno
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import IO

import pytest

from tldw_chatbook.Utils import app_shutdown

pytestmark = pytest.mark.unit

#: Windows has no SIGHUP.
_SIGHUP = getattr(signal, "SIGHUP", None)
_SIGNALS = [s for s in (signal.SIGTERM, signal.SIGINT, _SIGHUP) if s is not None]
_needs_hangup = pytest.mark.skipif(_SIGHUP is None, reason="POSIX only")


@pytest.fixture(autouse=True)
def _isolated_shutdown_state(monkeypatch):
    """A fresh module state per test, and a hard exit that never really exits."""
    real_signal = signal.signal  # a test may patch it past this fixture's end
    previous = {sig: signal.getsignal(sig) for sig in _SIGNALS}
    before = threading.enumerate()
    monkeypatch.setattr(app_shutdown, "_STATE", app_shutdown._ShutdownState())
    exits: list[int] = []
    monkeypatch.setattr(app_shutdown, "_hard_exit", exits.append)
    # A terminal's owner tells its whole process group: here pytest's own.
    monkeypatch.setattr(os, "killpg", lambda _group, _signal: None, raising=False)
    # Stand in for the entry point: without this the watchdog refuses to arm.
    app_shutdown.claim_process_exit()
    yield exits
    app_shutdown.disarm_exit_watchdog()
    for sig, handler in previous.items():
        real_signal(sig, handler)
    for thread in threading.enumerate():
        if thread.name == "tldw-exit-watchdog" and thread not in before:
            thread.join(30)  # stood down, but the next test may still count it
            assert not thread.is_alive(), "this test left a watchdog running"


# --- the CPython rule the removed code was built on top of -----------------


def test_daemon_flag_cannot_be_set_on_a_started_thread():
    """Why `thread.daemon = True` in a shutdown path was always a no-op."""
    stop = threading.Event()
    thread = threading.Thread(target=stop.wait, args=(30,), name="probe")
    thread.start()
    try:
        assert thread.daemon is False
        with pytest.raises(RuntimeError, match="daemon"):
            thread.daemon = True
        assert thread.daemon is False, "the flag stayed unchanged, as documented"
    finally:
        stop.set()
        thread.join(timeout=5)


def test_watchdog_thread_is_a_daemon(_isolated_shutdown_state):
    """Daemon-at-construction: the watchdog must not itself delay exit."""
    assert app_shutdown.arm_exit_watchdog(60.0, reason="test") is True
    watchdog = [t for t in threading.enumerate() if t.name == "tldw-exit-watchdog"]
    assert watchdog, "watchdog thread was not started"
    assert all(t.daemon for t in watchdog)


# --- the watchdog ----------------------------------------------------------


def test_watchdog_refuses_to_arm_when_no_entry_point_owns_the_process(monkeypatch):
    """An app under `run_test()` must not be able to kill the pytest process.

    `on_unmount` arms the watchdog, and Textual's test harness unmounts a
    real `TldwCli` inside a runner that then keeps going for thousands more
    tests. This gate is the reason that does not end in `os._exit`.
    """
    monkeypatch.setattr(app_shutdown, "_STATE", app_shutdown._ShutdownState())
    exits: list[int] = []
    monkeypatch.setattr(app_shutdown, "_hard_exit", exits.append)

    assert app_shutdown.owns_process_exit() is False
    assert app_shutdown.arm_exit_watchdog(0.05, reason="unowned") is False
    assert not [t for t in threading.enumerate() if t.name == "tldw-exit-watchdog"]
    time.sleep(0.3)
    assert exits == []


def test_installing_the_handlers_claims_the_process(monkeypatch):
    monkeypatch.setattr(app_shutdown, "_STATE", app_shutdown._ShutdownState())
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        assert app_shutdown.owns_process_exit() is False
        app_shutdown.install_termination_handlers()
        assert app_shutdown.owns_process_exit() is True
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def test_watchdog_hard_exits_only_after_the_grace_period(_isolated_shutdown_state):
    exits = _isolated_shutdown_state
    app_shutdown.arm_exit_watchdog(0.25, reason="test", exit_code=7)
    assert exits == [], "hard exit must not be the first action"
    deadline = time.monotonic() + 5.0
    while not exits and time.monotonic() < deadline:
        time.sleep(0.01)
    assert exits == [7]


def test_watchdog_stands_down_when_disarmed(_isolated_shutdown_state):
    exits = _isolated_shutdown_state
    app_shutdown.arm_exit_watchdog(0.3, reason="test")
    app_shutdown.disarm_exit_watchdog()
    time.sleep(0.6)
    assert exits == []


def test_arming_again_never_relaxes_an_existing_bound(_isolated_shutdown_state):
    exits = _isolated_shutdown_state
    assert app_shutdown.arm_exit_watchdog(0.25, reason="first", exit_code=7) is True
    # A later deadline must be ignored outright.
    assert app_shutdown.arm_exit_watchdog(120.0, reason="later") is False
    deadline = time.monotonic() + 5.0
    while not exits and time.monotonic() < deadline:
        time.sleep(0.01)
    assert exits == [7], "the tighter, earlier bound is the one that held"


def test_arming_tighter_replaces_the_running_watchdog(_isolated_shutdown_state):
    exits = _isolated_shutdown_state
    assert app_shutdown.arm_exit_watchdog(30.0, reason="loose", exit_code=1) is True
    assert app_shutdown.arm_exit_watchdog(0.25, reason="tight", exit_code=9) is True
    deadline = time.monotonic() + 5.0
    while not exits and time.monotonic() < deadline:
        time.sleep(0.01)
    assert exits == [9]
    # The superseded watchdog must have been stood down, not merely ignored:
    # a thread still asleep on the longer deadline is a live timer nobody can
    # cancel any more.
    app_shutdown.disarm_exit_watchdog()
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if not [t for t in threading.enumerate() if t.name == "tldw-exit-watchdog"]:
            break
        time.sleep(0.01)
    assert not [t for t in threading.enumerate() if t.name == "tldw-exit-watchdog"]


def test_a_laxer_arm_cannot_slip_through_the_thread_start_window(
    _isolated_shutdown_state,
):
    """The monotonic rule must hold while a watchdog is being started.

    Independent review (task-19561): `arm()` published `self._watchdog` under
    the lock but called `thread.start()` outside it, and the guard used to
    read `is_alive()` -- False for a constructed-but-unstarted thread. A
    second arm landing in that window was therefore let through *even with a
    laxer deadline*, relaxing a bound that was already running. Every arm
    site runs on the main thread, and a signal handler re-enters at a
    bytecode boundary, so the window is reachable without extra threads;
    `Thread.start` is patched here only to make it wide enough to hit
    deterministically.
    """
    state = app_shutdown._STATE
    real_start = threading.Thread.start
    in_window = threading.Event()
    release = threading.Event()

    def stalling_start(self):
        if self.name == "tldw-exit-watchdog" and not in_window.is_set():
            in_window.set()
            release.wait(5.0)
        return real_start(self)

    # The same-thread form of the window: a signal handler re-entering
    # `arm()` while the first one is inside `Thread.start()`. An RLock does
    # not stop this, so the guard itself has to.
    assert state.arm(20.0, "first", 1) is True
    assert state.arm(20.0, "reentrant", 143) is False
    state.stand_down()

    lax_result: list[bool] = []
    threading.Thread.start = stalling_start
    try:
        tight = threading.Thread(target=lambda: state.arm(0.5, "tight", 7))
        tight.start()
        assert in_window.wait(5.0), "never reached the thread-start window"
        # A laxer arm attempted from inside the window. Before the fix it saw
        # `is_alive() == False` and was allowed through; now `arm()` is
        # atomic, so it blocks on the lock and is then correctly refused.
        lax = threading.Thread(
            target=lambda: lax_result.append(state.arm(30.0, "lax", 1))
        )
        lax.start()
        time.sleep(0.1)
        release.set()
        lax.join(5.0)
        tight.join(5.0)
        assert lax_result == [False], "a laxer arm replaced a running bound"
        remaining = state._watchdog_deadline - time.monotonic()
        assert remaining < 5.0, f"the 0.5s bound was relaxed to ~{remaining:.1f}s"
    finally:
        release.set()
        threading.Thread.start = real_start


def test_a_stood_down_watchdog_waking_at_its_deadline_does_not_hard_exit(
    _isolated_shutdown_state,
):
    """`stand_down()` racing the deadline must still win.

    `_watch` used to decide purely on `_watchdog_deadline > deadline`, which
    a disarm cannot satisfy: it nulls the deadline. A disarm landing between
    the timeout and the check therefore still ended in `os._exit`.
    """
    exits = _isolated_shutdown_state
    state = app_shutdown._STATE
    state.stand_down()
    state._watchdog_deadline = None
    # A watchdog waking up on an expired deadline with an unset event.
    state._watch(time.monotonic() - 1.0, "stale", 9, threading.Event())
    assert exits == []


def test_a_superseded_watchdog_never_fires_even_on_a_tighter_replacement(
    _isolated_shutdown_state,
):
    """Identity, not deadline arithmetic, is what retires a replaced thread."""
    exits = _isolated_shutdown_state
    state = app_shutdown._STATE
    other = threading.Thread(target=lambda: None, name="tldw-exit-watchdog")
    state._watchdog = other
    # A TIGHTER replacement: the old `current > deadline` test does not fire
    # for this, so only the identity check can retire us.
    state._watchdog_deadline = time.monotonic() - 5.0
    state._watch(time.monotonic() - 1.0, "superseded", 9, threading.Event())
    assert exits == []


# --- configuration ---------------------------------------------------------


@pytest.mark.parametrize(
    ("configured", "expected"),
    [
        (45.0, 45.0),
        (0.0, app_shutdown._MIN_GRACE_SECONDS),
        (10_000.0, app_shutdown._MAX_GRACE_SECONDS),
        ("not a number", app_shutdown.DEFAULT_SHUTDOWN_GRACE_SECONDS),
        (float("inf"), app_shutdown.DEFAULT_SHUTDOWN_GRACE_SECONDS),
    ],
)
def test_grace_period_is_clamped_and_never_raises(monkeypatch, configured, expected):
    import tldw_chatbook.config as config_mod

    monkeypatch.setattr(
        config_mod, "get_cli_setting", lambda *a, **k: configured, raising=False
    )
    assert app_shutdown.graceful_shutdown_grace_seconds() == expected


def test_grace_period_falls_back_when_config_raises(monkeypatch):
    import tldw_chatbook.config as config_mod

    def _boom(*_a, **_k):
        raise RuntimeError("config is unreadable right now")

    monkeypatch.setattr(config_mod, "get_cli_setting", _boom, raising=False)
    assert (
        app_shutdown.graceful_shutdown_grace_seconds()
        == app_shutdown.DEFAULT_SHUTDOWN_GRACE_SECONDS
    )


# --- the grace period is enforced against healthy work ---------------------
#
# Independent review found a HIGH regression at a 20 s default: a clean quit
# (`app.exit()`, no signal) with one ordinary `run_worker(..., thread=True)`
# holding an open `BEGIN IMMEDIATE` died at 20.1 s with rc 1 and the
# transaction abandoned, where the merge base waited 28.8 s and committed. The
# cliff was exactly the grace period, and Textual thread workers cannot be
# interrupted, so this is any long ingest/export running when the user quits.
#
# These tests run the real shape at 1/20th scale so they finish in seconds.

#: Wall-clock divisor. The absolute numbers below are the real ones scaled by
#: this, so the test costs ~2 s instead of ~2 minutes while pinning the same
#: ordering.
_TIME_SCALE = 0.05

#: The default this fix replaced. Kept as a literal on purpose: the point of
#: the test is that going back to it re-breaks the case below.
_SUPERSEDED_DEFAULT_GRACE = 20.0

#: The reviewer's measured background job -- the one that sits between the old
#: default and the new one.
_LONG_JOB_SECONDS = 30.0


def _commit_after(db_path, seconds: float, committed: threading.Event) -> None:
    """A stand-in for a thread worker holding an open write transaction.

    Non-daemon and uninterruptible, exactly like the default-executor thread
    a `run_worker(..., thread=True)` job runs on: nothing shutdown can do
    will make this finish sooner.
    """
    import sqlite3

    conn = sqlite3.connect(db_path)
    try:
        conn.execute("CREATE TABLE IF NOT EXISTS t (v TEXT)")
        conn.commit()
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("INSERT INTO t (v) VALUES ('stmt1')")
        time.sleep(seconds)
        conn.execute("INSERT INTO t (v) VALUES ('stmt2')")
        conn.commit()
        committed.set()
    finally:
        conn.close()


def _rows(db_path) -> list[str]:
    import sqlite3

    conn = sqlite3.connect(db_path)
    try:
        return [r[0] for r in conn.execute("SELECT v FROM t")]
    except Exception:
        return []
    finally:
        conn.close()


def test_the_default_grace_outlives_a_long_background_job():
    """The constant itself, stated as the requirement it has to meet.

    This is the fast guard: dropping `DEFAULT_SHUTDOWN_GRACE_SECONDS` back to
    20 s fails here immediately, without waiting for the timing test below.
    """
    assert app_shutdown.DEFAULT_SHUTDOWN_GRACE_SECONDS > _LONG_JOB_SECONDS, (
        "a background job of this length must be able to finish its write "
        "during a clean quit; see the module docstring for the measurement"
    )
    assert (
        app_shutdown.DEFAULT_SHUTDOWN_GRACE_SECONDS <= app_shutdown._MAX_GRACE_SECONDS
    )


def test_a_long_job_commits_within_the_default_grace(
    tmp_path, _isolated_shutdown_state
):
    """At the default grace, a 30 s-class job still lands its transaction."""
    exits = _isolated_shutdown_state
    db_path = str(tmp_path / "job.db")
    committed = threading.Event()

    worker = threading.Thread(
        target=_commit_after,
        args=(db_path, _LONG_JOB_SECONDS * _TIME_SCALE, committed),
        name="probe-thread-worker",
    )
    worker.start()
    try:
        app_shutdown.arm_exit_watchdog(
            app_shutdown.DEFAULT_SHUTDOWN_GRACE_SECONDS * _TIME_SCALE,
            reason="clean quit",
        )
        assert committed.wait(30.0), "the job never finished"
        # The assertion that matters: the watchdog had not fired by the time
        # the write landed. Ordering, not wall clock -- a loaded machine
        # slows both sides.
        assert exits == [], "the watchdog killed a healthy job mid-transaction"
        assert _rows(db_path) == ["stmt1", "stmt2"]
    finally:
        worker.join(30.0)


def test_the_superseded_20s_default_would_have_abandoned_that_write(
    tmp_path, _isolated_shutdown_state
):
    """The red half: this is what a 20 s grace does to the same job.

    Kept as a live test rather than a comment so the regression stays
    visible -- if someone lowers the default back, the test above goes red
    and this one explains why.
    """
    exits = _isolated_shutdown_state
    db_path = str(tmp_path / "job.db")
    committed = threading.Event()

    worker = threading.Thread(
        target=_commit_after,
        args=(db_path, _LONG_JOB_SECONDS * _TIME_SCALE, committed),
        name="probe-thread-worker",
    )
    worker.start()
    try:
        app_shutdown.arm_exit_watchdog(
            _SUPERSEDED_DEFAULT_GRACE * _TIME_SCALE, reason="clean quit"
        )
        deadline = time.monotonic() + 30.0
        while not exits and time.monotonic() < deadline:
            time.sleep(0.01)
        assert exits, "the watchdog should have fired at the shorter grace"
        # The process would have died here. Nothing is committed yet, and the
        # worker cannot be interrupted to make it so.
        assert not committed.is_set()
        assert _rows(db_path) == [], "the transaction was still open"
    finally:
        worker.join(30.0)


# --- signal handling -------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_requests", [0, 2])
async def test_research_startup_shutdown_settles_the_issued_callback(
    cancel_requests: int,
) -> None:
    from types import SimpleNamespace

    from tldw_chatbook.Backup_Recovery.runtime_producer_lifetime import (
        ResearchStartupLifetime,
        call_research_local as call_local,
        drain_research_startup,
        run_research_startup,
    )

    app = SimpleNamespace(
        research_startup_lifetime=ResearchStartupLifetime(),
        research_startup_is_closing=lambda: False,
    )
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    returned = threading.Event()
    published = []

    def read() -> None:
        loop.call_soon_threadsafe(entered.set)
        try:
            assert release.wait(10), "test never released the native callback"
        finally:
            returned.set()

    async def startup() -> None:
        published.append(await call_local(read))

    issued = asyncio.create_task(run_research_startup(app, startup))
    drain = repeated_drain = None
    try:
        await asyncio.wait_for(entered.wait(), timeout=10)
        drain = asyncio.create_task(drain_research_startup(app))
        await asyncio.sleep(0)
        assert app.research_startup_lifetime.closed
        assert not drain.done()
        repeated_drain = asyncio.create_task(drain_research_startup(app))
        await asyncio.sleep(0)
        assert not repeated_drain.done()
        for _ in range(cancel_requests):
            issued.cancel()
            await asyncio.sleep(0)
        assert not issued.done()
        assert not drain.done()
        assert not returned.is_set()

        async def late_startup() -> None:
            pytest.fail("shutdown admitted another startup worker")

        await run_research_startup(app, late_startup)
    finally:
        release.set()
        tasks = [task for task in (issued, drain, repeated_drain) if task is not None]
        await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=10)

    assert issued.cancelled() and published == []
    assert drain is not None and drain.result() is None
    assert repeated_drain is not None and repeated_drain.result() is None
    assert returned.is_set() and not app.research_startup_lifetime.reads
    assert await call_local(lambda: "ordinary call") == "ordinary call"


class _FakeApp:
    def __init__(self) -> None:
        self.exited = 0

    def exit(self) -> None:
        self.exited += 1


def test_first_signal_asks_the_app_to_exit_instead_of_hard_exiting(
    _isolated_shutdown_state,
):
    exits = _isolated_shutdown_state

    async def _scenario():
        app = _FakeApp()
        app_shutdown.register_running_app(app)
        app_shutdown._handle_termination_signal(signal.SIGTERM, None)
        # Delivered through the loop, so it lands on the next tick.
        assert app.exited == 0
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        return app

    app = asyncio.run(_scenario())
    assert app.exited == 1, "SIGTERM ran the ordinary shutdown path"
    assert exits == [], "no hard exit on the first signal"
    assert app_shutdown.termination_requested() is True


def test_a_signal_arms_a_bound_even_when_config_is_unreadable(
    _isolated_shutdown_state, monkeypatch
):
    """The handler must not depend on config to get *a* bound in place.

    Reading `[general] shutdown_grace_seconds` imports and locks the config
    module and can do file I/O; "the escape hatch does not exist yet" is a
    bad state to discover that from. The handler arms an unconditional
    backstop first.
    """
    import tldw_chatbook.config as config_mod

    def _boom(*_a, **_k):
        raise RuntimeError("config is unreadable right now")

    monkeypatch.setattr(config_mod, "get_cli_setting", _boom, raising=False)

    with pytest.raises(SystemExit):
        app_shutdown._handle_termination_signal(signal.SIGTERM, None)

    assert app_shutdown._STATE._watchdog_deadline is not None, "no bound was armed"
    assert [t for t in threading.enumerate() if t.name == "tldw-exit-watchdog"]


def test_a_signal_honours_a_configured_grace_larger_than_the_default(
    _isolated_shutdown_state, monkeypatch
):
    """The backstop must not silently clamp the user's own, larger value.

    This is why the backstop is `_MAX_GRACE_SECONDS` and not the default:
    arming the default first would refuse a configured 250s as "laxer" and
    bound the user at 120s -- the abandoned-write direction the grace period
    exists to avoid.
    """
    import tldw_chatbook.config as config_mod

    configured = 250.0
    assert configured > app_shutdown.DEFAULT_SHUTDOWN_GRACE_SECONDS
    monkeypatch.setattr(
        config_mod, "get_cli_setting", lambda *a, **k: configured, raising=False
    )

    before = time.monotonic()
    with pytest.raises(SystemExit):
        app_shutdown._handle_termination_signal(signal.SIGTERM, None)

    remaining = app_shutdown._STATE._watchdog_deadline - before
    assert remaining == pytest.approx(configured, abs=5.0), (
        f"configured {configured}s was not honoured; bound is ~{remaining:.0f}s"
    )


def test_second_signal_escalates_to_a_hard_exit(_isolated_shutdown_state):
    exits = _isolated_shutdown_state

    async def _scenario():
        app = _FakeApp()
        app_shutdown.register_running_app(app)
        app_shutdown._handle_termination_signal(signal.SIGTERM, None)
        app_shutdown._handle_termination_signal(signal.SIGTERM, None)

    asyncio.run(_scenario())
    assert exits == [143], "128 + SIGTERM"


def test_signal_without_a_running_app_unwinds_rather_than_amputating(
    _isolated_shutdown_state,
):
    exits = _isolated_shutdown_state
    with pytest.raises(SystemExit) as excinfo:
        app_shutdown._handle_termination_signal(signal.SIGTERM, None)
    assert excinfo.value.code == 143
    assert exits == [], "SystemExit unwinds through finally blocks; os._exit does not"


def test_unregistering_removes_only_the_matching_app(_isolated_shutdown_state):
    async def _scenario():
        first, second = _FakeApp(), _FakeApp()
        app_shutdown.register_running_app(first)
        app_shutdown.unregister_running_app(second)
        assert app_shutdown._STATE.app_and_loop()[0] is first
        app_shutdown.unregister_running_app(first)
        assert app_shutdown._STATE.app_and_loop()[0] is None

    asyncio.run(_scenario())


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_mounting_the_real_app_under_test_arms_no_watchdog(monkeypatch):
    """The end-to-end version of the gate, through the real `on_unmount`.

    `TldwCli.on_unmount` calls `arm_exit_watchdog`. Under `run_test()` that
    must produce nothing: no watchdog thread, and no `_hard_exit` scheduled
    against the pytest process a few seconds later.
    """
    from tldw_chatbook.app import TldwCli

    monkeypatch.setattr(app_shutdown, "_STATE", app_shutdown._ShutdownState())
    exits: list[int] = []
    monkeypatch.setattr(app_shutdown, "_hard_exit", exits.append)

    app = TldwCli()
    async with app.run_test() as pilot:
        await pilot.pause()
        assert app_shutdown._STATE.app_and_loop()[0] is app

    assert app_shutdown.owns_process_exit() is False
    assert not [t for t in threading.enumerate() if t.name == "tldw-exit-watchdog"], (
        "an app under test must never arm the process-exit watchdog"
    )
    assert exits == []
    assert app_shutdown._STATE.app_and_loop()[0] is None, "unmount unregistered it"


def test_install_termination_handlers_is_idempotent(_isolated_shutdown_state):
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        app_shutdown.install_termination_handlers()
        assert signal.getsignal(signal.SIGTERM) is (
            app_shutdown._handle_termination_signal
        )
        assert signal.getsignal(signal.SIGINT) is (
            app_shutdown._handle_termination_signal
        )
        # A second call must not reinstall (both entry points call it).
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        app_shutdown.install_termination_handlers()
        assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


# --- a failed installation must not disable the mechanism forever ----------
#
# Qodo review of PR #1972. `install_termination_handlers` used to call
# `claim_process_exit()` and latch `_handlers_installed` BEFORE attempting
# `signal.signal`, and it swallows installation errors. One failure therefore
# produced the worst available pair of outcomes at once: no signal handlers,
# ever (every later call short-circuited on the latch), plus a live watchdog
# that could still hard-exit the process, because the claim had gone through.


def _failing_signal(*_args, **_kwargs):
    raise ValueError("signal only works in main thread of the main interpreter")


def test_a_failed_install_claims_nothing_and_arms_nothing(monkeypatch):
    """The embedded case: no handlers, no claim, no watchdog. Inert."""
    monkeypatch.setattr(app_shutdown, "_STATE", app_shutdown._ShutdownState())
    exits: list[int] = []
    monkeypatch.setattr(app_shutdown, "_hard_exit", exits.append)
    monkeypatch.setattr(app_shutdown.signal, "signal", _failing_signal)

    app_shutdown.install_termination_handlers()

    assert app_shutdown.owns_process_exit() is False, (
        "an install that installed nothing must not claim the process's exit"
    )
    assert app_shutdown.arm_exit_watchdog(0.05, reason="unowned") is False
    assert not [t for t in threading.enumerate() if t.name == "tldw-exit-watchdog"]
    time.sleep(0.3)
    assert exits == [], "a watchdog was armed for handlers that do not exist"


def test_a_failed_install_stays_retryable(monkeypatch):
    """Failing once must not be what stops the second entry point working."""
    monkeypatch.setattr(app_shutdown, "_STATE", app_shutdown._ShutdownState())
    monkeypatch.setattr(app_shutdown, "_hard_exit", lambda code: None)
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    real_signal = signal.signal

    monkeypatch.setattr(app_shutdown.signal, "signal", _failing_signal)
    try:
        app_shutdown.install_termination_handlers()
        assert app_shutdown._STATE.handlers_installed is False, (
            "a failed install latched, so no later call can ever succeed"
        )

        # Now from somewhere it *can* install -- the main thread, the real API.
        monkeypatch.setattr(app_shutdown.signal, "signal", real_signal)
        app_shutdown.install_termination_handlers()

        assert signal.getsignal(signal.SIGTERM) is (
            app_shutdown._handle_termination_signal
        )
        assert signal.getsignal(signal.SIGINT) is (
            app_shutdown._handle_termination_signal
        )
        assert app_shutdown.owns_process_exit() is True, (
            "a successful install owns the exit it is now able to request"
        )
        assert app_shutdown._STATE.handlers_installed is True
    finally:
        for sig, handler in previous.items():
            real_signal(sig, handler)


def test_a_partial_install_claims_the_exit_but_stays_retryable(monkeypatch):
    """One handler live is enough to need a bound, not enough to stop trying.

    A live SIGTERM handler asks the app to exit gracefully, and that ask has
    to be bounded -- so the claim is right. But SIGINT is still missing, so
    latching would make the gap permanent.
    """
    monkeypatch.setattr(app_shutdown, "_STATE", app_shutdown._ShutdownState())
    monkeypatch.setattr(app_shutdown, "_hard_exit", lambda code: None)
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    real_signal = signal.signal

    def half_failing(sig, handler):
        if sig == signal.SIGINT:
            raise OSError("cannot install this one")
        return real_signal(sig, handler)

    monkeypatch.setattr(app_shutdown.signal, "signal", half_failing)
    try:
        app_shutdown.install_termination_handlers()

        assert signal.getsignal(signal.SIGTERM) is (
            app_shutdown._handle_termination_signal
        )
        assert app_shutdown.owns_process_exit() is True
        assert app_shutdown._STATE.handlers_installed is False, (
            "the signal that failed must still be retryable"
        )

        monkeypatch.setattr(app_shutdown.signal, "signal", real_signal)
        app_shutdown.install_termination_handlers()
        assert signal.getsignal(signal.SIGINT) is (
            app_shutdown._handle_termination_signal
        )
        assert app_shutdown._STATE.handlers_installed is True
    finally:
        for sig, handler in previous.items():
            real_signal(sig, handler)
        app_shutdown.disarm_exit_watchdog()


# --- fork children (TASK-42653) ---------------------------------------------


def test_a_fork_child_of_the_app_ends_by_sigterm_and_the_app_keeps_its_handler(
    monkeypatch,
):
    """TASK-42653: Chunking's regex child is a fork of the app.

    It inherited the graceful handler, which with an app registered queues an
    exit on the child's copy of the loop and returns, so ``terminate()`` left
    the child matching past ``join(1)``. A fork child now gets the default
    disposition back; the app keeps its handler.
    """
    import multiprocessing as mp
    from types import SimpleNamespace

    from tldw_chatbook.Chunking.engine.exceptions import ProcessingError
    from tldw_chatbook.Chunking.engine.strategies.ebook_chapters import (
        EbookChapterChunkingStrategy,
    )

    fork = mp.get_context("fork")
    started: list = []

    def process(*args, **kwargs):
        child = fork.Process(*args, **kwargs)
        started.append(child)
        return child

    recording = SimpleNamespace(Queue=fork.Queue, Process=process)
    monkeypatch.setattr(mp, "get_context", lambda method: recording)
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}

    async def regex_past_its_deadline() -> None:
        app_shutdown.register_running_app(SimpleNamespace(exit=lambda: None))
        strategy = EbookChapterChunkingStrategy.__new__(EbookChapterChunkingStrategy)
        with pytest.raises(ProcessingError, match="timed out"):
            strategy._run_finditer_process(r"(a+)+$", "a" * 40 + "b", 0, 0.3)

    try:
        app_shutdown.install_termination_handlers()
        asyncio.run(regex_past_its_deadline())
        (child,) = started
        # terminate() then join(1): ended by the SIGTERM itself, not alive.
        assert child.exitcode == -signal.SIGTERM
        # The forking thread got its signals back after the fork (review m1).
        assert not {signal.SIGTERM, signal.SIGINT} & signal.pthread_sigmask(
            signal.SIG_BLOCK, []
        )
        for sig in (signal.SIGTERM, signal.SIGINT):
            assert signal.getsignal(sig) is app_shutdown._handle_termination_signal
    finally:
        for child in started:
            if child.is_alive():
                child.kill()
            child.join(5)
        for sig, handler in previous.items():
            signal.signal(sig, handler)


# --- a closed terminal (TASK-48440) ------------------------------------------


@_needs_hangup
@pytest.mark.parametrize(
    ("sequence", "hard_exits"),
    [
        # A closing window sends two: its shell's and the kernel's.
        ("HUP-HUP-HUP", []),
        ("TERM-HUP", []),
        ("HUP-TERM", []),
        ("HUP-TERM-TERM", [143]),
        ("TERM-HUP-TERM", [143]),
    ],
)
def test_a_hangup_asks_the_app_to_exit_and_is_never_an_escalation(
    _isolated_shutdown_state, sequence, hard_exits
):
    """TASK-48440: only a repeated SIGTERM or SIGINT means "end it now"."""

    async def _scenario():
        app = _FakeApp()
        app_shutdown.register_running_app(app)
        for name in sequence.split("-"):
            signum = getattr(signal, f"SIG{name}")
            app_shutdown._handle_termination_signal(signum, None)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        return app

    app = asyncio.run(_scenario())
    assert app.exited >= 1
    assert _isolated_shutdown_state == hard_exits
    assert app_shutdown.termination_requested() is True


@_needs_hangup
def test_a_hangup_without_an_app_unwinds_unless_a_quit_is_under_way(
    _isolated_shutdown_state,
):
    """TASK-48440: closing the window right after Ctrl+Q must not cut the quit short.

    By then the app is unregistered and the process only waits for its last
    threads. ``SystemExit`` would end that wait, and with it their writes.
    """
    app_shutdown.arm_exit_watchdog(60.0, reason="app shutdown")
    app_shutdown._handle_termination_signal(signal.SIGHUP, None)
    assert app_shutdown.termination_requested() is True

    app_shutdown.disarm_exit_watchdog()  # as at startup: nothing is quitting yet
    with pytest.raises(SystemExit) as excinfo:
        app_shutdown._handle_termination_signal(signal.SIGHUP, None)
    assert excinfo.value.code == 129
    assert _isolated_shutdown_state == []


@_needs_hangup
@pytest.mark.parametrize(
    ("name", "owner", "claimed", "copies"),
    [
        ("HUP", True, True, 1),
        ("HUP", False, True, 0),
        ("TERM", True, True, 0),
        ("HUP", True, False, 0),  # no deadline yet, so the copy would never stop
    ],
)
def test_only_a_terminals_owner_passes_a_hangup_on_and_only_once(
    monkeypatch, name, owner, claimed, copies
):
    """TASK-48440: the kernel tells the owner alone, a shell tells everyone."""
    signum, passed_on = getattr(signal, f"SIG{name}"), []

    def killpg(*call):
        passed_on.append(call)
        app_shutdown._handle_termination_signal(signum, None)  # it gets a copy too

    monkeypatch.setattr(os, "killpg", killpg)
    monkeypatch.setattr(os, "getsid", lambda _pid: os.getpid() if owner else 1)
    monkeypatch.setattr(app_shutdown._STATE, "_owns_process_exit", claimed)

    with pytest.raises(SystemExit):
        app_shutdown._handle_termination_signal(signum, None)

    assert passed_on == [(0, signum)] * copies


@_needs_hangup
@pytest.mark.parametrize(
    "at_start", [signal.SIG_DFL, signal.SIG_IGN], ids=["default", "ignored"]
)
def test_a_hangup_ignored_at_the_start_stays_ignored(
    _isolated_shutdown_state, at_start
):
    """TASK-48440: ``nohup`` starts the process with SIGHUP ignored."""
    signal.signal(signal.SIGHUP, at_start)

    app_shutdown.install_termination_handlers()

    handled = app_shutdown._handle_termination_signal
    assert signal.getsignal(signal.SIGTERM) is handled
    assert signal.getsignal(signal.SIGHUP) is (
        signal.SIG_IGN if at_start is signal.SIG_IGN else handled
    )
    assert app_shutdown._STATE.handlers_installed is True


@_needs_hangup
def test_a_fork_child_of_the_app_ends_by_a_hangup(_isolated_shutdown_state):
    """TASK-48440: as TASK-42653, for the signal of a closed terminal."""
    import multiprocessing as mp

    signal.signal(signal.SIGHUP, signal.SIG_DFL)  # pytest may run under nohup
    app_shutdown.install_termination_handlers()
    child = mp.get_context("fork").Process(target=time.sleep, args=(60,))
    child.start()
    try:
        os.kill(child.pid, signal.SIGHUP)
        child.join(20)
        assert child.exitcode == -signal.SIGHUP
        assert signal.getsignal(signal.SIGHUP) is (
            app_shutdown._handle_termination_signal
        )
    finally:
        if child.is_alive():
            child.kill()
        child.join(5)


@pytest.mark.parametrize("told_to_end", [False, True])
def test_no_restart_for_a_restore_after_a_signal_ended_the_app(
    monkeypatch, tmp_path, told_to_end
):
    """TASK-48440: with its terminal closed, the new app would run on unseen."""
    from tldw_chatbook import cli
    from tldw_chatbook.Backup_Recovery import launcher, recovery_restart
    from tldw_chatbook.Utils import startup_logging

    request = recovery_restart.RecoveryRestart(None, tmp_path / "config.toml")

    def run_until_quit():
        if told_to_end:
            app_shutdown._STATE.record_signal(signal.SIGTERM)
        return request

    restarts = []
    monkeypatch.setattr(sys, "argv", ["tldw-cli"])
    # It rewires the process's logging, which the tests after this one share.
    monkeypatch.setattr(startup_logging, "quiet_startup_stderr", lambda: None)
    monkeypatch.setattr(launcher, "startup_unlock", lambda: None)
    monkeypatch.setitem(
        sys.modules,
        "tldw_chatbook.app",
        SimpleNamespace(main_cli_runner=run_until_quit),
    )
    monkeypatch.setattr(recovery_restart, "restart", restarts.append)

    cli.main_cli_runner()

    assert restarts == ([] if told_to_end else [request])


#: The app's own signal handlers, driver and guards around a small screen that
#: never stops painting. ``argv``: the terminal's descriptor and the event log.
_APP_ON_A_TERMINAL = r"""
import os, signal, subprocess, sys, threading, time

os.login_tty(int(sys.argv[1]))
from textual.app import App
from textual.widgets import Static
from tldw_chatbook.Utils import app_shutdown
from tldw_chatbook.Utils.text_selection_crash_guard import TextualAppGuards


def note(text):
    with open(sys.argv[2], "a") as log:
        log.write(text + "\n")


def wait_for(text):
    while text not in open(sys.argv[2]).read():
        time.sleep(0.01)


class Host(TextualAppGuards, App):
    def compose(self):
        yield Static(id="body")

    def on_mount(self):
        app_shutdown.register_running_app(self)
        self.painted = 0
        self.set_interval(0.01, self.paint)
        threading.Thread(target=self.watch_output, daemon=True).start()

    def paint(self):
        self.painted += 1
        self.query_one("#body").update(f"{self.painted} " * 400)

    def watch_output(self):
        while not self._driver._writer_thread._queue.full():
            time.sleep(0.01)
        note("output is stuck")

    async def on_unmount(self):
        note("quitting")
        wait_for("second hangup")
        child.wait()  # as the app waits for another profile's app
        threading.Thread(target=self.write_last_rows).start()
        app_shutdown.unregister_running_app(self)

    def write_last_rows(self):
        wait_for("third hangup")
        time.sleep(1)  # were the wait for this thread cut short, it would end here
        note("last rows written")


app_shutdown.graceful_shutdown_grace_seconds = lambda: 30.0
signal.signal(signal.SIGHUP, signal.SIG_DFL)  # pytest may run under nohup
app_shutdown.install_termination_handlers()
child = subprocess.Popen(["sleep", "300"])
try:
    Host().run()
    note("run() returned")
except BaseException as error:
    note(f"run() raised {error!r}")
    raise
"""


@_needs_hangup
def test_only_a_dead_terminal_moves_the_output_and_only_its_descriptor(tmp_path):
    """TASK-48440: any other failed write stays an error."""
    from tldw_chatbook.Utils.text_selection_crash_guard import _TerminalOutput

    def failing(number: int) -> SimpleNamespace:
        def write(_text: str) -> None:
            raise OSError(number, os.strerror(number))

        return SimpleNamespace(write=write, fileno=file.fileno)

    def is_moved(handle: IO[str]) -> bool:
        return os.path.samestat(os.fstat(handle.fileno()), os.stat(os.devnull))

    with (tmp_path / "one").open("w") as file, (tmp_path / "two").open("w") as other:
        with pytest.raises(BrokenPipeError):
            _TerminalOutput(failing(errno.EPIPE)).write("text")
        assert not is_moved(file)
        _TerminalOutput(failing(errno.EIO)).write("text")
        assert is_moved(file)
        assert not is_moved(other)


@_needs_hangup
@pytest.mark.parametrize(
    "quitting, stopped", [(False, False), (True, False), (True, True)]
)
def test_a_quit_starts_the_driver_again_only_after_a_stop(quitting, stopped):
    """TASK-48440: the Linux kernel sends a SIGCONT along with its SIGHUP.

    Textual answers it by starting its output and input threads. In a quit
    nothing would stop them again. An app that SIGTSTP stopped needs them: its
    output thread is gone, so the quit would block on the full queue.
    """
    from textual.app import App

    from tldw_chatbook.Utils.text_selection_crash_guard import TextualAppGuards

    class Host(TextualAppGuards, App):
        pass

    driver_class = Host().get_driver_class()
    driver = driver_class.__new__(driver_class)  # __init__ installs handlers
    driver._auto_restart, driver._must_signal_resume = True, stopped
    starts = []
    driver.resume_application_mode = lambda: starts.append("started")
    if quitting:
        app_shutdown._STATE.record_signal(signal.SIGHUP)

    driver._sigcont_application(signal.SIGCONT, None)

    assert starts == ([] if quitting and not stopped else ["started"])


@_needs_hangup
def test_a_quit_finishes_when_its_terminal_is_gone(tmp_path):
    """TASK-48440: a real quit on a real terminal that is closed.

    The worst order, a dropped SSH connection: nobody reads the terminal any
    more, the app blocks on its full output queue, and only then the terminal
    goes away. The quit steps must run and end the process by themselves. More
    hangups, during those steps and while the process waits for its last thread,
    must change nothing. Each brings a SIGCONT, as on Linux, which Textual
    answers by starting its threads again; none of them may outlive the quit.
    The kernel gives the hangup only to the terminal's owner, here the app. Its
    children must learn it at once, as they do from a shell: the quit waits for
    one of them, another profile's app.
    """
    import pty

    events = tmp_path / "events"
    events.touch()

    def wait_for(text: str) -> list[str]:
        deadline = time.monotonic() + 60
        while text not in events.read_text() and process.poll() is None:
            assert time.monotonic() < deadline, events.read_text()
            time.sleep(0.02)
        return events.read_text().splitlines()

    def hang_up_again(name: str) -> None:
        process.send_signal(signal.SIGHUP)
        process.send_signal(signal.SIGCONT)
        with events.open("a") as log:
            log.write(name + "\n")

    master, slave = pty.openpty()
    environment = {
        **os.environ,
        **{
            name: str(tmp_path)
            for name in ("HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME")
        },
        "TLDW_CONFIG_PATH": str(tmp_path / "config.toml"),
        "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
        "TERM": "xterm-256color",
    }
    environment.pop("TEXTUAL_DRIVER", None)
    process = subprocess.Popen(
        [sys.executable, "-c", _APP_ON_A_TERMINAL, str(slave), str(events)],
        env=environment,
        pass_fds=(slave,),
    )
    try:
        os.close(slave)
        assert wait_for("output is stuck") == ["output is stuck"]
        os.close(master)  # the kernel sends the first hangup
        assert "quitting" in wait_for("quitting")
        hang_up_again("second hangup")
        assert "run() returned" in wait_for("run() returned")
        hang_up_again("third hangup")
        code = process.wait(60)
        assert events.read_text().splitlines() == [
            "output is stuck",
            "quitting",
            "second hangup",
            "run() returned",
            "third hangup",
            "last rows written",
        ]
        assert code == 0
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(10)
