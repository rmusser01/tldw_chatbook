"""TASK-41135: a teardown that hangs after a failed test still times out.

pytest-timeout cancels its timer on any test failure, so before the re-arm
hook (`pytest_exception_interact` in Tests/private_profile.py) each fixture
below slept its full 60 s and the run reported only the call failure. Two
hanging finalizers pin that the re-armed timer repeats: a one-shot timer
frees only the first.
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_HANGING_TEARDOWN = """
import time

import pytest


@pytest.fixture
def hangs_on_teardown():
    yield
    time.sleep(60)


@pytest.fixture
def also_hangs_on_teardown():
    yield
    time.sleep(60)


def test_fails(hangs_on_teardown, also_hangs_on_teardown):
    assert False
"""


def test_teardown_after_a_failed_call_is_still_timed_out(tmp_path):
    (tmp_path / "test_hang.py").write_text(_HANGING_TEARDOWN, encoding="utf-8")
    environment = {
        name: value
        for name, value in os.environ.items()
        if name != "PYTEST_ADDOPTS" and not name.startswith("PYTEST_XDIST")
    }
    environment.update(
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        PYTHONPATH=str(PROJECT_ROOT),
        PYTHON_KEYRING_BACKEND="keyring.backends.null.Keyring",
    )
    started = time.monotonic()
    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "pytest_timeout",
            "-p",
            "Tests.private_profile",
            "-p",
            "no:cacheprovider",
            "--noconftest",
            "--rootdir",
            str(tmp_path),
            "-c",
            os.devnull,
            "--timeout=2",
            str(tmp_path / "test_hang.py"),
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=180,
    )
    elapsed = time.monotonic() - started
    output = run.stdout + run.stderr
    assert "Timeout" in output, output
    assert elapsed < 40, (elapsed, output)


_BLOCKS = """
import asyncio
import concurrent.futures
import threading
import time

import pytest

HOLD = 90


@pytest.fixture
def gate():
    gate = threading.Event()
    yield gate
    gate.set()


async def test_timeout_lands_in_another_task():
    lock = threading.Lock()
    lock.acquire()

    async def holds_the_loop():
        lock.acquire(timeout=HOLD)

    asyncio.get_running_loop().create_task(holds_the_loop())
    await asyncio.sleep(HOLD)


def test_timeout_then_the_exit_joins_a_blocked_thread(gate):
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        pool.submit(gate.wait, HOLD).result()


def test_every_timeout_is_swallowed():
    deadline = time.monotonic() + HOLD
    while time.monotonic() < deadline:
        try:
            time.sleep(HOLD)
        except BaseException:
            pass
"""


def _run_child(tmp_path, name, source, *, timeout, bound=150):
    """Run ``source`` as a pytest child with this module's hooks as a plugin.

    Returns:
        Its output, its return code and the seconds it took.
    """
    (tmp_path / name).write_text(source, encoding="utf-8")
    environment = {
        name: value
        for name, value in os.environ.items()
        if name != "PYTEST_ADDOPTS" and not name.startswith("PYTEST_XDIST")
    }
    environment.update(
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        PYTHONPATH=str(PROJECT_ROOT),
        PYTHON_KEYRING_BACKEND="keyring.backends.null.Keyring",
        FT_START_FILE=str(tmp_path / "started"),
    )
    started = time.monotonic()
    child = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "pytest_timeout",
            "-p",
            "pytest_asyncio.plugin",
            "-p",
            "Tests.private_profile",
            "-p",
            "no:cacheprovider",
            "--noconftest",
            "--rootdir",
            str(tmp_path),
            "-c",
            os.devnull,
            "-o",
            "asyncio_mode=auto",
            "-v",
            f"--timeout={timeout}",
            str(tmp_path / name),
        ],
        cwd=tmp_path,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        output, _ = child.communicate(timeout=bound)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)
        output, _ = child.communicate()
    return output, child.returncode, time.monotonic() - started


_POSIX_SIGNALS = pytest.mark.skipif(
    not hasattr(signal, "SIGALRM") or not hasattr(os, "killpg"),
    reason="needs SIGALRM (pytest-timeout's signal method) and killpg",
)


@_POSIX_SIGNALS
def test_a_blocked_test_fails_by_name_whatever_its_first_timeout_hit(tmp_path):
    """TASK-41029: pytest-timeout's SIGALRM fires once, and its failure can miss.

    It lands in an asyncio task that is not the test's (that task dies, the
    test waits on), or in a wait the test repeats on its way out (a thread
    pool's exit join). Either way the test then blocked with no timer left,
    which left an idle xdist worker for hours. The alarm now repeats, and a
    test that swallows every one is ended by name, with its stacks, at
    ``_BACKSTOP_TIMEOUTS`` of its timeout. Before the fix this child ran out
    the 90 s holds and the bound below. With a 3 s timeout the first two
    shapes fail at the second alarm (6 s), 1.5 s before the backstop.
    """
    output, returncode, elapsed = _run_child(
        tmp_path, "test_blocks.py", _BLOCKS, timeout=3
    )
    assert elapsed < 60, (elapsed, output)
    for name in (
        "test_timeout_lands_in_another_task",
        "test_timeout_then_the_exit_joins_a_blocked_thread",
    ):
        # -v prints the outcome after pytest-timeout's own stack dump.
        outcome = re.search(
            rf"test_blocks.py::{name} \++ Timeout \++.*?(PASSED|FAILED|ERROR)",
            output,
            re.S,
        )
        assert outcome and outcome[1] == "FAILED", output
    assert (
        "Timeout backstop: test_blocks.py::test_every_timeout_is_swallowed "
        "still running" in output
    ), output
    # Its stacks: the main thread first, inside the swallowing loop.
    dump = output[output.index("Timeout backstop: test_blocks.py") :]
    assert dump.index("--- thread MainThread\n") < dump.index(
        "--- thread timeout backstop"
    ), output
    assert ", in test_every_timeout_is_swallowed\n" in dump, output
    assert returncode == 1, (returncode, output)


_HANG_AFTER = """
import os
import time

import pytest

HOLD = 60


@pytest.fixture
def swallows_teardown_alarms():
    yield
    deadline = time.monotonic() + HOLD
    while time.monotonic() < deadline:
        try:
            time.sleep(HOLD)
        except BaseException:
            pass


def test_times_out_then_hangs_in_teardown(swallows_teardown_alarms):
    with open(os.environ["FT_START_FILE"], "w") as started:
        started.write(repr(time.time()))
    time.sleep(HOLD)
"""


@_POSIX_SIGNALS
def test_the_backstop_counts_from_the_first_arming(tmp_path):
    """TASK-41029 review M2: the re-arm after a timed-out call keeps the deadline.

    pytest-timeout's failure re-arms the timer for the teardown, and the
    backstop used to restart with it, so a call that timed out at T and then
    hung in teardown was ended at T + 2.5 T. It is ended at 2.5 T.
    """
    output, returncode, _ = _run_child(
        tmp_path, "test_hang_after.py", _HANG_AFTER, timeout=3
    )
    ended = time.time()
    assert (
        "Timeout backstop: test_hang_after.py::test_times_out_then_hangs_in_teardown"
        in output
    ), output
    ran = ended - float((tmp_path / "started").read_text())
    # 2.5 x 3 s = 7.5 s; the old restart ended it at 10.5 s.
    assert 6.0 < ran < 9.5, (ran, output)
    assert returncode == 1, (returncode, output)


_SHORT_LIMIT_PARENT = """
import asyncio
import sys

import pytest

from Tests.private_profile import private_profile_test

# Stands in for the child pytest: it runs 8 s, inside the parent's T + 20 s
# lead, then writes the passing report the parent reads.
STAND_IN = (
    "import os, time; time.sleep(8); "
    "d = os.path.dirname(os.environ['TLDW_TEST_PRIVATE_PROFILE_STACKS']); "
    "open(os.path.join(d, 'pytest.xml'), 'w').write("
    "'<testsuite><testcase name=\\"test_a_short_limit_parent\\"/></testsuite>')"
)


@pytest.fixture(autouse=True)
def stand_in_child(monkeypatch):
    spawn = asyncio.create_subprocess_exec

    async def stand_in(*command, **options):
        return await spawn(sys.executable, "-c", STAND_IN, **options)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", stand_in)


@pytest.mark.timeout(2)
@private_profile_test
async def test_a_short_limit_parent(request):
    pass
"""


@_POSIX_SIGNALS
def test_a_private_profile_parent_keeps_its_child_lead(tmp_path):
    """TASK-41029 review M3: the backstop leaves a parent its child's lead.

    A ``@private_profile_test`` parent moves its own alarm 20 s later and
    waits for its child until then. With a 2 s limit the backstop (2.5 T =
    5 s) used to end the parent while its child was still in budget.
    """
    output, returncode, _ = _run_child(
        tmp_path, "test_short_parent.py", _SHORT_LIMIT_PARENT, timeout=2
    )
    assert "Timeout backstop" not in output, output
    assert "1 passed" in output, output
    assert returncode == 0, (returncode, output)


def test_the_root_conftest_registers_the_repeat_and_backstop(request):
    """TASK-41029: every run gets the wrapper from Tests/conftest.py.

    The pin above loads it into its child with ``-p``; this one checks the
    session itself, which no ``-p`` reaches.
    """
    hooks = request.config.pluginmanager.hook.pytest_timeout_set_timer
    assert any(
        impl.function.__module__ == "Tests.private_profile"
        for impl in hooks.get_hookimpls()
    ), [impl.function.__module__ for impl in hooks.get_hookimpls()]


def test_backstop_cancellation_race_does_not_exit_after_cancel(monkeypatch):
    """Issue #4041: a callback already started when cancel_both runs must not exit."""
    import threading
    from types import SimpleNamespace

    from Tests import private_profile

    state_lock = threading.Lock()
    state = {"cancelled": False}
    exits = []
    writes = []

    def stacks_while_test_finishes(_label: str) -> str:
        # Simulate the test finishing and running cancel_both() mid-callback.
        with state_lock:
            state["cancelled"] = True
        return "stacks"

    monkeypatch.setattr(private_profile, "_is_main_thread_debugging", lambda: False)
    monkeypatch.setattr(private_profile, "_stacks_text", stacks_while_test_finishes)
    monkeypatch.setattr(private_profile.os, "_exit", exits.append)
    monkeypatch.setattr(private_profile.os, "write", lambda fd, data: writes.append((fd, data)))

    fake_item = SimpleNamespace(
        nodeid="test_fake.py::test_raced",
        config=SimpleNamespace(pluginmanager=SimpleNamespace(getplugin=lambda _name: None)),
    )
    fake_settings = SimpleNamespace(timeout=1.0, disable_debugger_detection=False)

    private_profile._end_the_hung_test(
        fake_item, fake_settings, 2.5, state_lock=state_lock, state=state
    )
    assert exits == [], "cancelled backstop still called os._exit"
    assert writes == [], "cancelled backstop still wrote timeout banner"


def test_backstop_detects_main_thread_only_debugger_from_timer_thread(monkeypatch):
    """Issue #4041: main-thread-only debugger trace suppresses backstop, non-debugger does not."""
    import bdb
    import threading
    from types import SimpleNamespace

    from Tests import private_profile

    exits = []
    monkeypatch.setattr(private_profile.os, "_exit", exits.append)
    monkeypatch.setattr(private_profile.os, "write", lambda _fd, _data: 0)

    fake_item = SimpleNamespace(
        nodeid="test_fake.py::test_debugged",
        config=SimpleNamespace(pluginmanager=SimpleNamespace(getplugin=lambda _name: None)),
    )
    enabled_settings = SimpleNamespace(timeout=1.0, disable_debugger_detection=False)
    disabled_settings = SimpleNamespace(timeout=1.0, disable_debugger_detection=True)

    debugger = bdb.Bdb()
    debugger.reset()
    debugger_trace = debugger.trace_dispatch

    def noop_trace(_frame, _event, _arg):
        return noop_trace

    previous_trace = sys.gettrace()
    try:
        # Real debugger trace on MainThread suppresses the backstop from a timer thread.
        sys.settrace(debugger_trace)
        worker = threading.Thread(
            target=private_profile._end_the_hung_test,
            args=(fake_item, enabled_settings, 2.5),
        )
        worker.start()
        worker.join(timeout=5)
        assert not worker.is_alive()
        assert exits == [], "backstop exited while MainThread had an active debugger trace"

        # Control: disable_debugger_detection=True still allows the backstop to exit.
        control = threading.Thread(
            target=private_profile._end_the_hung_test,
            args=(fake_item, disabled_settings, 2.5),
        )
        control.start()
        control.join(timeout=5)
        assert not control.is_alive()
        assert exits == [1]

        # Non-debugger tracer (e.g. coverage.py) must NOT suppress the backstop.
        exits.clear()
        sys.settrace(noop_trace)
        non_debugger = threading.Thread(
            target=private_profile._end_the_hung_test,
            args=(fake_item, enabled_settings, 2.5),
        )
        non_debugger.start()
        non_debugger.join(timeout=5)
        assert not non_debugger.is_alive()
        assert exits == [1], "non-debugger trace suppressed the timeout backstop"
    finally:
        sys.settrace(previous_trace)
