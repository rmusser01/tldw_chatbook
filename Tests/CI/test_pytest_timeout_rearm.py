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


def test_a_blocked_test_fails_by_name_whatever_its_first_timeout_hit(tmp_path):
    """TASK-41029: pytest-timeout's SIGALRM fires once, and its failure can miss.

    It lands in an asyncio task that is not the test's (that task dies, the
    test waits on), or in a wait the test repeats on its way out (a thread
    pool's exit join). Either way the test then blocked with no timer left,
    which left an idle xdist worker for hours. The alarm now repeats, and a
    test that swallows every one is ended by name, with its stacks, at
    ``_BACKSTOP_TIMEOUTS`` of its timeout. Before the fix this child ran out
    the 90 s holds and the bound below.
    """
    (tmp_path / "test_blocks.py").write_text(_BLOCKS, encoding="utf-8")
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
            "--timeout=2",
            str(tmp_path / "test_blocks.py"),
        ],
        cwd=tmp_path,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        output, _ = child.communicate(timeout=150)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)
        output, _ = child.communicate()
    elapsed = time.monotonic() - started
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
    assert "--- thread MainThread\n" in output, output
    assert ", in test_every_timeout_is_swallowed\n" in output, output
    assert child.returncode == 1, (child.returncode, output)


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
