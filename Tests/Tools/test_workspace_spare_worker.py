"""The one idle workspace tool worker: who may take it, and what ends it (TASK-40608).

``Tests/Tools/test_workspace_tool_executor.py`` drives real workers through a
whole call. These tests pin the rules of the spare itself with stand-in
processes, one rule a test: a spare that died or belongs to another
environment is never served, two calls at once never share one, a spare that
cannot be started costs the call nothing, the exit and pause hooks exist
before a spare does, and a forked child never keeps the worker's pipes open.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time

import pytest

import tldw_chatbook.Tools.workspace_tool_executor as executor

_KEY = (("python", "-I", "-m", "worker"), (("PATH", "one"),))
_OTHER_KEY = (("python", "-I", "-m", "worker"), (("PATH", "two"),))


class _Stream:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _Worker:
    """A stand-in for one ``subprocess.Popen`` worker that never got a request."""

    _next_pid = 70_000

    def __init__(self, *, exited: bool = False) -> None:
        type(self)._next_pid += 1
        self.pid = type(self)._next_pid
        self.exited = exited
        self.kills = 0
        self.waits = 0
        self.stdin, self.stdout, self.stderr = _Stream(), _Stream(), _Stream()

    def poll(self) -> int | None:
        return 0 if self.exited else None

    def kill(self) -> None:
        self.kills += 1
        self.exited = True

    def wait(self, timeout: float | None = None) -> int:
        self.waits += 1
        return 0

    @property
    def pipes_closed(self) -> bool:
        return self.stdin.closed and self.stdout.closed and self.stderr.closed


@pytest.fixture
def spares(monkeypatch):
    """Empty spare state, stand-in spawns, and no hooks left behind.

    Yields:
        The list of stand-in workers spawned during the test.
    """
    spawned: list[_Worker] = []

    def spawn(environment):
        worker = _Worker()
        spawned.append(worker)
        return worker

    monkeypatch.setattr(executor, "_spare", None)
    monkeypatch.setattr(executor, "_spare_starting", set())
    monkeypatch.setattr(executor, "_SPARE_WORKERS", True)
    monkeypatch.setattr(executor, "_spawn_worker", spawn)
    monkeypatch.setattr(executor, "_install_spare_hooks", lambda: None)
    yield spawned
    with executor._spare_lock:
        executor._spare = None


def _wait_until_started(key=_KEY) -> None:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        with executor._spare_lock:
            if key not in executor._spare_starting:
                return
        time.sleep(0.005)
    raise AssertionError("the background start never finished")


def test_a_started_spare_is_taken_once_by_the_same_environment(spares):
    """The next call with the same command and environment gets that process."""
    executor._start_spare(_KEY, {"PATH": "one"})
    _wait_until_started()
    (worker,) = spares
    assert executor.spare_worker_pid() == worker.pid
    assert executor._take_spare(_KEY) is worker
    assert executor._take_spare(_KEY) is None
    assert worker.kills == 0 and not worker.pipes_closed


def test_a_spare_that_has_exited_is_not_taken(spares):
    """A dead idle worker is released and the call starts its own."""
    dead = _Worker(exited=True)
    executor._spare = (_KEY, dead)
    assert executor._take_spare(_KEY) is None
    assert dead.pipes_closed and executor._spare is None


def test_a_spare_for_another_environment_is_ended_not_taken(spares):
    """A worker started with another PATH never serves this call."""
    other = _Worker()
    executor._spare = (_OTHER_KEY, other)
    assert executor._take_spare(_KEY) is None
    assert other.kills == 1 and other.pipes_closed and executor._spare is None


def test_only_one_of_several_calls_at_once_takes_the_spare(spares):
    """Each process serves exactly one request, however the calls race."""
    worker = _Worker()
    executor._spare = (_KEY, worker)
    callers = 8
    barrier = threading.Barrier(callers)
    taken: list[object] = []

    def call() -> None:
        barrier.wait(timeout=10)
        taken.append(executor._take_spare(_KEY))

    threads = [threading.Thread(target=call) for _ in range(callers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert len(taken) == callers
    assert [process for process in taken if process is not None] == [worker]
    assert worker.kills == 0


def test_only_one_start_runs_for_one_environment(spares, monkeypatch):
    """Calls that arrive while a spare is starting do not start another."""
    release = threading.Event()
    real_spawn = executor._spawn_worker

    def slow_spawn(environment):
        assert release.wait(timeout=10)
        return real_spawn(environment)

    monkeypatch.setattr(executor, "_spawn_worker", slow_spawn)
    for _ in range(5):
        executor._start_spare(_KEY, {"PATH": "one"})
    release.set()
    _wait_until_started()
    assert len(spares) == 1


def test_a_pause_that_begins_while_the_spare_starts_ends_it(spares, monkeypatch):
    """Usability is checked again under the lock, after the process exists."""
    real_spawn = executor._spawn_worker

    def spawn_then_pause(environment):
        worker = real_spawn(environment)
        monkeypatch.setattr(executor, "_SPARE_WORKERS", False)  # as a pause would
        return worker

    monkeypatch.setattr(executor, "_spawn_worker", spawn_then_pause)
    executor._start_spare(_KEY, {"PATH": "one"})
    _wait_until_started()
    (worker,) = spares
    assert executor._spare is None, "a worker was installed while spares were off"
    assert worker.kills == 1 and worker.pipes_closed


def test_a_spare_that_cannot_be_started_leaves_nothing_behind(spares, monkeypatch):
    """A failed spawn is forgotten; the next call may try again."""

    def failing_spawn(environment):
        raise OSError("no more processes")

    monkeypatch.setattr(executor, "_spawn_worker", failing_spawn)
    executor._start_spare(_KEY, {"PATH": "one"})
    _wait_until_started()
    assert executor._spare is None and executor._spare_starting == set()


def test_a_start_thread_that_cannot_start_costs_the_call_nothing(spares, monkeypatch):
    """A spare is an optimisation: no thread, no spare, and no error either.

    ``Thread.start`` raises ``RuntimeError`` when the process cannot create a
    thread. That used to leave the call that already had its worker to fail,
    and the environment marked as starting for good.
    """

    class _NoThread:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def start(self) -> None:
            raise RuntimeError("can't start new thread")

    # ``executor.threading`` is the real module: keep the replacement to the call.
    with monkeypatch.context() as scoped:
        scoped.setattr(executor.threading, "Thread", _NoThread)
        try:
            executor._start_spare(_KEY, {"PATH": "one"})
        except RuntimeError as error:
            failure = str(error)
        else:
            failure = None
    assert failure is None, "a spare that could not start failed the call"
    assert executor._spare_starting == set()
    assert executor._spare is None and spares == []


def test_exit_and_pause_hooks_are_registered_once_and_retried(monkeypatch):
    """Both hooks exist before a spare can; a failed one is tried again.

    The idle worker is ended at interpreter exit and when storage pauses.
    The flag used to be set before either hook was registered, and a pause
    hook that could not be imported was never tried again.
    """
    import atexit

    from tldw_chatbook.Backup_Recovery import storage_admission

    name = "tldw_chatbook.Backup_Recovery.storage_admission"
    registered: list[object] = []
    listeners: list[object] = []
    monkeypatch.setattr(atexit, "register", registered.append)
    monkeypatch.setattr(storage_admission, "_pause_listeners", listeners)
    monkeypatch.setattr(executor, "_spare_exit_hook", False)
    monkeypatch.setattr(executor, "_spare_pause_hook", False)

    monkeypatch.setitem(sys.modules, name, None)  # the import fails
    executor._install_spare_hooks()
    assert registered == [executor.retire_spare_worker] and listeners == []
    assert executor._spare_pause_hook is False

    monkeypatch.setitem(sys.modules, name, storage_admission)
    for _ in range(3):
        executor._install_spare_hooks()
    assert registered == [executor.retire_spare_worker]
    assert listeners == [executor.retire_spare_worker]
    assert executor._spare_exit_hook is True and executor._spare_pause_hook is True


def test_a_forked_child_drops_its_copies_of_the_idle_worker_pipes(spares):
    """After fork the child closes the pipes and never touches the process.

    The worker belongs to the parent. The child must not kill it, wait for
    it, or keep its stdin open (the worker reads its request to end-of-file).
    """
    worker = _Worker()
    executor._spare = (_KEY, worker)
    executor._spare_starting.add(_OTHER_KEY)
    lock = executor._spare_lock
    assert lock.acquire(timeout=5)  # as another thread of the parent might hold it
    try:
        executor._forget_spare_in_forked_child()
        assert executor._spare_lock is not lock
        assert executor._spare is None and executor._spare_starting == set()
        assert worker.pipes_closed
        assert worker.kills == 0 and worker.waits == 0
        assert executor._take_spare(_KEY) is None  # the new lock is usable
    finally:
        lock.release()
        executor._spare_lock = lock


@pytest.mark.skipif(not hasattr(os, "fork"), reason="fork without exec is POSIX only")
def test_a_forked_helper_does_not_hold_the_idle_worker_request_open():
    """A fork-without-exec child must not delay the next tool call.

    The worker reads its request with ``stdin.read()``, which returns at
    end-of-file. A forked helper (the ebook chapter matcher, a process pool)
    inherits the write end of an idle worker's stdin; while it held it, the
    worker that had just been handed a request waited for that helper to
    exit, and the call timed out.
    """
    reader = "import sys; sys.stdout.buffer.write(b'got:' + sys.stdin.buffer.read())"
    process = subprocess.Popen(
        [sys.executable, "-c", reader],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    release_read, release_write = os.pipe()
    child = None
    try:
        with executor._spare_lock:
            previous, executor._spare = executor._spare, (_KEY, process)
        try:
            child = os.fork()
            if child == 0:  # the helper: holds whatever it inherited until told
                try:
                    os.close(release_write)
                    os.read(release_read, 1)
                finally:
                    os._exit(0)
        finally:
            with executor._spare_lock:
                executor._spare = previous
        process.stdin.write(b"request")
        process.stdin.close()
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            pytest.fail("the worker saw no end-of-file while a forked helper lived")
        assert process.stdout.read() == b"got:request"
    finally:
        os.close(release_write)
        os.close(release_read)
        if child:
            os.waitpid(child, 0)
        if process.poll() is None:
            process.kill()
        process.wait(timeout=10)
        for stream in (process.stdout, process.stderr):
            stream.close()
