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
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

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


class Probe(App):
    @work(thread=True)
    def plain_worker(self):
        pair("thread-worker")

    @work(thread=True)
    def loader_worker(self):
        in_fd_protection_window("fd-protection-window")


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


def _run_probe(home: Path, *, verbose: bool = False) -> tuple[str, str, str]:
    """Run the probe in a child with an isolated profile.

    Returns:
        The child's fd-2 stderr, the text of its private log file, and what
        the running app's print capture received.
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
    return (
        result.stderr,
        log_file.read_text(encoding="utf-8"),
        report["captured_prints"],
    )


@pytest.fixture(scope="module")
def quiet_probe(tmp_path_factory) -> tuple[str, str, str]:
    """The probe under the default (quiet) startup."""
    return _run_probe(tmp_path_factory.mktemp("echo-home"))


def test_probe_stderr_is_observed(quiet_probe) -> None:
    """Negative control: without it, a clean stderr would prove nothing.

    TASK-21147 keeps main-thread WARNINGs on the terminal before the TUI
    starts and after it exits; that is unchanged.
    """
    stderr, _, _ = quiet_probe
    assert "echo-probe pre-tui main-thread warning" in stderr
    assert "echo-probe post-tui main-thread warning" in stderr


@pytest.mark.parametrize("record", TUI_RECORDS)
def test_worker_thread_record_never_reaches_the_terminal(quiet_probe, record) -> None:
    """AC #1/#3: a record from a thread with no active app stays off fd 2,
    including inside the fd-protection window and the parse-pool redirect."""
    stderr, _, _ = quiet_probe
    assert record not in stderr, stderr[-2000:]


@pytest.mark.parametrize("record", TUI_RECORDS)
def test_worker_thread_record_is_not_printed_at_all(quiet_probe, record) -> None:
    """The console handler drops the echo rather than relying on whatever
    ``sys.stderr`` happens to be bound to when the record arrives."""
    _, _, captured = quiet_probe
    assert record not in captured, captured[-2000:]


@pytest.mark.parametrize("record", TUI_RECORDS)
def test_worker_thread_record_still_reaches_the_log(quiet_probe, record) -> None:
    """AC #2: only the terminal echo goes; the private log keeps every record,
    errors included."""
    _, log_text, _ = quiet_probe
    assert record in log_text


def test_main_thread_record_with_an_active_app_stays_off_the_terminal(
    quiet_probe,
) -> None:
    """Unchanged: a main-thread record during the TUI goes to ``app.log``."""
    stderr, log_text, captured = quiet_probe
    assert "echo-probe app-main-thread warning" not in stderr
    assert "echo-probe app-main-thread warning" not in captured
    assert "echo-probe app-main-thread warning" in log_text


def test_pre_tui_worker_thread_record_goes_to_the_log_only(quiet_probe) -> None:
    """Before the TUI starts, a worker-thread record goes to the log, not the
    terminal (TASK-34100.13's direction for pre-TUI notices)."""
    stderr, log_text, _ = quiet_probe
    for record in (
        "echo-probe pre-tui-raw-thread warning",
        "echo-probe pre-tui-raw-thread error",
    ):
        assert record not in stderr
        assert record in log_text


def test_verbose_startup_still_echoes_main_thread_records(tmp_path) -> None:
    """TLDW_VERBOSE_STARTUP=1 still lifts the WARNING cap on the pre-TUI
    terminal (TASK-21147); worker-thread records stay off it either way."""
    stderr, log_text, captured = _run_probe(tmp_path, verbose=True)
    assert "Logging setup complete." in stderr  # an INFO record
    assert "echo-probe pre-tui main-thread warning" in stderr
    for record in TUI_RECORDS:
        assert record not in stderr
        assert record not in captured
        assert record in log_text
