"""TASK-34100.44: worker-thread log records never print over the running TUI.

The root logger's console handler is Textual's ``TextualHandler``. Its
``emit`` hands a record to ``app.log`` when the emitting context has an
active app, and otherwise *prints it to ``sys.stderr``*. A Textual thread
worker (``loop.run_in_executor`` does not copy the context) and any raw
thread have no active app, so their records took the print branch.

Normally ``sys.stderr`` is Textual's capture object and the print is
harmless. Two process-wide windows point it at the terminal instead:
``protect_file_descriptors()`` rebinds it to fd 2 around the embedding-model
load, and the ingest parse pool is built under
``redirect_stderr(sys.__stderr__)``. A ``huggingface_hub`` WARNING raised in
the first window was drawn over the tab bar during a first Library import.

These tests run the real ``configure_application_logging`` in a child
process, so the assertions read the real fd 2 and the real private log file.
The child also proves its stderr is observed: a main-thread WARNING logged
before the app starts and after it exits must still print there (TASK-21147
keeps those on the pre-TUI terminal).

Headless caveat: the child runs the app with ``run_test()``, and headless
Textual forwards captured prints to ``sys.__stderr__``. A real terminal app
does not, so the probe points that forward at a buffer. fd 2 then shows only
what the real app leaks (the two windows), and the buffer shows the
harmless echo that went through Textual's capture. Before the fix, every
worker record lands in one or the other; after it, in neither.

A worker can also hand work to the UI loop without ``app.call_from_thread``
(``asyncio.run_coroutine_threadsafe`` or ``loop.call_soon_threadsafe``). The
coroutine or callback then runs on the main thread in the worker's copied
context, which has no active app either, so its records took the print
branch too (review finding F1).

The child sets ``TEXTUAL_LOG``, Textual's own log-to-file switch, so a
main-thread record inside the app can be shown to reach ``app.log`` rather
than merely to stay off the terminal.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]

#: Records the child logs while its app runs. None may reach fd 2; every one
#: must reach the private log file.
TUI_RECORDS = (
    "echo-probe raw-thread warning",
    "echo-probe raw-thread error",
    "echo-probe thread-worker warning",
    "echo-probe thread-worker error",
    "echo-probe fd-protection-window warning",
    "echo-probe fd-protection-window error",
    "echo-probe parse-pool-redirect warning",
    "echo-probe parse-pool-redirect error",
    "echo-probe coroutine-threadsafe warning",
    "echo-probe coroutine-threadsafe error",
    "echo-probe callback-threadsafe warning",
    "echo-probe callback-threadsafe error",
    "echo-probe fd-window-coroutine warning",
    "echo-probe fd-window-coroutine error",
    "echo-probe fd-window-callback warning",
    "echo-probe fd-window-callback error",
)

_PROBE = r"""
import asyncio
import contextlib
import io
import json
import logging
import sys
import threading

from textual import work
from textual.app import App
from textual.css.query import QueryError

from tldw_chatbook.config import get_cli_log_file_path
from tldw_chatbook.Logging_Config import configure_application_logging
from tldw_chatbook.Utils.fd_protection import protect_file_descriptors


class EarlyApp:
    # The shape app_entry.initialize_early_logging configures logging with.
    app_config = {"general": {"log_level": "INFO"}}
    _rich_log_handler = None

    def query_one(self, *args, **kwargs):
        raise QueryError("no UI before the app runs")


configure_application_logging(EarlyApp())
lib = logging.getLogger("third_party.lib")


def pair(tag):
    lib.warning("echo-probe %s warning", tag)
    lib.error("echo-probe %s error", tag)


def on_raw_thread(target, *args):
    thread = threading.Thread(target=target, args=args)
    thread.start()
    thread.join()


def in_fd_protection_window(tag):
    # The embedding-model load enters this window on its worker thread.
    with protect_file_descriptors():
        pair(tag)


async def pair_on_loop(tag):
    pair(tag)


def hand_to_loop(loop, coroutine_tag, callback_tag):
    # A worker handing work to the UI loop without app.call_from_thread: the
    # coroutine and the callback run on the main thread in the worker's
    # copied context, which has no active app.
    asyncio.run_coroutine_threadsafe(pair_on_loop(coroutine_tag), loop).result(30)
    done = threading.Event()

    def callback():
        try:
            pair(callback_tag)
        finally:
            done.set()

    loop.call_soon_threadsafe(callback)
    if not done.wait(30):
        raise RuntimeError("the loop callback never ran")


class Probe(App):
    @work(thread=True)
    def plain_worker(self):
        pair("thread-worker")

    @work(thread=True)
    def loader_worker(self):
        in_fd_protection_window("fd-protection-window")

    @work(thread=True)
    def handoff_worker(self, loop):
        hand_to_loop(loop, "coroutine-threadsafe", "callback-threadsafe")

    @work(thread=True)
    def loader_handoff_worker(self, loop):
        with protect_file_descriptors():
            hand_to_loop(loop, "fd-window-coroutine", "fd-window-callback")


captured_prints = io.StringIO()


async def run_app():
    app = Probe()
    async with app.run_test():
        # A terminal app keeps captured prints off the terminal; headless
        # forwards them to sys.__stderr__ (textual/app.py, App._print).
        app._original_stderr = captured_prints
        lib.warning("echo-probe app-main-thread warning")
        on_raw_thread(pair, "raw-thread")
        await app.plain_worker().wait()
        await app.loader_worker().wait()
        loop = asyncio.get_running_loop()
        await app.handoff_worker(loop).wait()
        await app.loader_handoff_worker(loop).wait()
        # The ingest parse pool is built under this redirect on the UI thread
        # while other threads keep logging.
        with contextlib.redirect_stderr(sys.__stderr__):
            on_raw_thread(pair, "parse-pool-redirect")


lib.warning("echo-probe pre-tui main-thread warning")
on_raw_thread(pair, "pre-tui-raw-thread")
asyncio.run(run_app())
lib.warning("echo-probe post-tui main-thread warning")

for handler in logging.getLogger().handlers:
    handler.flush()
sys.stdout.write(
    json.dumps(
        {
            "log_file": str(get_cli_log_file_path()),
            "captured_prints": captured_prints.getvalue(),
        }
    )
)
"""


class ProbeResult(NamedTuple):
    """What one probe run left in each place a record can go."""

    stderr: str
    """The child's fd 2: the terminal."""
    log_text: str
    """The private log file (the root file handler)."""
    captured: str
    """What the running app's print capture received."""
    textual_log: str
    """What reached ``app.log`` (Textual's ``TEXTUAL_LOG`` file)."""


def _run_probe(home: Path, *, verbose: bool = False) -> ProbeResult:
    """Run the probe in a child with an isolated profile.

    Returns:
        Where the child's records went.
    """
    # Drops TLDW_VERBOSE_STARTUP and TLDW_CONFIG_PATH with the rest.
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("XDG_", "TLDW_"))
    }
    env["HOME"] = str(home)
    env["TLDW_CONFIG_PATH"] = str(home / ".config" / "tldw_cli" / "config.toml")
    env["PYTHON_KEYRING_BACKEND"] = "keyring.backends.null.Keyring"
    textual_log = home / "textual.log"
    env["TEXTUAL_LOG"] = str(textual_log)
    if verbose:
        env["TLDW_VERBOSE_STARTUP"] = "1"
    result = subprocess.run(
        [sys.executable, "-c", _PROBE],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    report = json.loads(result.stdout.strip().splitlines()[-1])
    log_file = Path(report["log_file"])
    assert log_file.is_relative_to(home), log_file
    return ProbeResult(
        stderr=result.stderr,
        log_text=log_file.read_text(encoding="utf-8"),
        captured=report["captured_prints"],
        textual_log=textual_log.read_text(encoding="utf-8"),
    )


@pytest.fixture(scope="module")
def quiet_probe(tmp_path_factory) -> ProbeResult:
    """The probe under the default (quiet) startup."""
    return _run_probe(tmp_path_factory.mktemp("echo-home"))


def test_probe_stderr_is_observed(quiet_probe) -> None:
    """Negative control: without it, a clean stderr would prove nothing.

    TASK-21147 keeps main-thread WARNINGs on the terminal before the TUI
    starts and after it exits; that is unchanged.
    """
    stderr = quiet_probe.stderr
    assert "echo-probe pre-tui main-thread warning" in stderr
    assert "echo-probe post-tui main-thread warning" in stderr


@pytest.mark.parametrize("record", TUI_RECORDS)
def test_worker_thread_record_never_reaches_the_terminal(quiet_probe, record) -> None:
    """AC #1/#3: a record from a thread with no active app stays off fd 2,
    including inside the fd-protection window and the parse-pool redirect.

    On pre-fix code this is RED for the records logged while ``sys.stderr``
    pointed at the terminal (the fd-protection-window, parse-pool-redirect,
    fd-window-coroutine and fd-window-callback records). For the others it
    guards a different regression: a record bypassing Textual's capture.
    """
    stderr = quiet_probe.stderr
    assert record not in stderr, stderr[-2000:]


@pytest.mark.parametrize("record", TUI_RECORDS)
def test_worker_thread_record_is_not_printed_at_all(quiet_probe, record) -> None:
    """The console handler drops the echo rather than relying on whatever
    ``sys.stderr`` happens to be bound to when the record arrives.

    On pre-fix code this is RED for the records logged outside those windows
    (raw-thread, thread-worker, coroutine-threadsafe, callback-threadsafe),
    whose echo went through Textual's capture. Together with the fd-2 test
    above, every record is RED in exactly one of the two; keep both.
    """
    captured = quiet_probe.captured
    assert record not in captured, captured[-2000:]


@pytest.mark.parametrize("record", TUI_RECORDS)
def test_worker_thread_record_still_reaches_the_log(quiet_probe, record) -> None:
    """AC #2: only the terminal echo goes; the private log keeps every record,
    errors included."""
    assert record in quiet_probe.log_text


def test_main_thread_record_with_an_active_app_stays_off_the_terminal(
    quiet_probe,
) -> None:
    """Unchanged: a main-thread record during the TUI is not printed."""
    record = "echo-probe app-main-thread warning"
    assert record not in quiet_probe.stderr
    assert record not in quiet_probe.captured
    assert record in quiet_probe.log_text


def test_main_thread_record_with_an_active_app_still_goes_to_app_log(
    quiet_probe,
) -> None:
    """Unchanged: that record still reaches ``app.log`` exactly once.

    Without this, a handler that dropped every record would pass the test
    above, which only proves the record was not printed.
    """
    assert quiet_probe.textual_log.count("echo-probe app-main-thread warning") == 1


def test_pre_tui_worker_thread_record_goes_to_the_log_only(quiet_probe) -> None:
    """Before the TUI starts, a worker-thread record goes to the log, not the
    terminal (TASK-34100.13's direction for pre-TUI notices)."""
    for record in (
        "echo-probe pre-tui-raw-thread warning",
        "echo-probe pre-tui-raw-thread error",
    ):
        assert record not in quiet_probe.stderr
        assert record in quiet_probe.log_text


def test_verbose_startup_still_echoes_main_thread_records(tmp_path) -> None:
    """TLDW_VERBOSE_STARTUP=1 still lifts the WARNING cap on the pre-TUI
    terminal (TASK-21147); worker-thread records stay off it either way."""
    probe = _run_probe(tmp_path, verbose=True)
    assert "Logging setup complete." in probe.stderr  # an INFO record
    assert "echo-probe pre-tui main-thread warning" in probe.stderr
    for record in TUI_RECORDS:
        assert record not in probe.stderr
        assert record not in probe.captured
        assert record in probe.log_text
