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

The main-thread drop applies only while a Textual app owns the running loop
(review round r2, g14-r2-1). ``tldw-cli --serve`` configures this same root
handler and then runs the aiohttp server loop on the main thread with no TUI;
a WARNING or ERROR logged in that loop is the operator's only sign that a
served session failed, so it must still print. The probe app registers
itself and its loop in ``on_mount`` exactly as ``TldwCli`` does
(``Utils/app_shutdown.register_running_app``); the serve probe below runs the
same main-thread records with and without such a registration, and once with
the private file sink disabled.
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
from tldw_chatbook.Utils.app_shutdown import (
    register_running_app,
    unregister_running_app,
)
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
    def on_mount(self):
        # What TldwCli.on_mount does (app.py), so the handler can tell that a
        # Textual app owns this loop.
        register_running_app(self)

    def on_unmount(self):
        unregister_running_app(self)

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


#: Main-thread records the serve probe logs inside a running event loop that
#: no Textual app owns (``tldw-cli --serve``'s server loop): a task and a loop
#: callback, each through stdlib logging and through loguru's forward sink.
SERVE_LOOP_RECORDS = tuple(
    f"serve-probe server-loop {where} {via} {level}"
    for where in ("task", "callback")
    for via in ("stdlib", "loguru")
    for level in ("warning", "error")
)

#: The same records logged while a registered app owns the running loop.
APP_OWNED_LOOP_RECORDS = tuple(
    record.replace("server-loop", "app-owned-loop") for record in SERVE_LOOP_RECORDS
)

#: A profile whose private file sink cannot install: an invalid configured log
#: filename takes ``_configure_private_file_logging``'s real "File logging
#: disabled: persistent sink setup failed" branch, the one an unsafe target or
#: ``RecoveryRequired`` also takes.
NO_FILE_SINK_CONFIG = '[logging]\nlog_filename = "not/a/basename"\n'

#: Records an app's ``on_unmount`` logs with no active app. Textual dispatches
#: Unmount only after it has left application mode (``App.run_async`` awaits
#: ``_shutdown`` once ``_process_messages`` has returned), while the app is
#: still registered: ``TldwCli`` unregisters last in its unmount.
UNMOUNT_RECORDS = (
    "unmount-probe unmounting worker-thread error",
    "unmount-probe unmounting main-thread error",
)

#: Records the worker probe logs from a raw thread before any app runs.
WORKER_PROBE_RECORDS = {
    level: f"worker-probe pre-tui {level}" for level in ("info", "warning", "error")
}

_WORKER_PROBE = r"""
import json
import logging
import os
import sys
import threading

from textual.css.query import QueryError

from tldw_chatbook.config import get_cli_log_file_path
from tldw_chatbook.Logging_Config import (
    PrivateRotatingFileHandler,
    configure_application_logging,
)


class EarlyApp:
    # The shape app_entry.initialize_early_logging configures logging with.
    app_config = {"general": {"log_level": "INFO"}}
    _rich_log_handler = None

    def query_one(self, *args, **kwargs):
        raise QueryError("no UI before the app runs")


configure_application_logging(EarlyApp())
if os.environ.get("PROBE_MAINTENANCE_CLOSE"):
    # What Backup_Recovery/runtime_maintenance.retire_local_caches does to
    # the file sink while storage maintenance holds it.
    for handler in tuple(logging.getLogger().handlers):
        if type(handler) is PrivateRotatingFileHandler:
            PrivateRotatingFileHandler._maintenance_close_admission(handler)
lib = logging.getLogger("third_party.lib")


def records():
    lib.info("worker-probe pre-tui info")
    lib.warning("worker-probe pre-tui warning")
    lib.error("worker-probe pre-tui error")


thread = threading.Thread(target=records)
thread.start()
thread.join()

for handler in logging.getLogger().handlers:
    handler.flush()
sys.stdout.write(
    json.dumps(
        {
            "log_file": str(get_cli_log_file_path()),
            "handlers": [type(h).__name__ for h in logging.getLogger().handlers],
        }
    )
)
"""

_UNMOUNT_PROBE = r"""
import asyncio
import contextvars
import json
import logging
import sys
import threading

from textual.app import App
from textual.css.query import QueryError

from tldw_chatbook.config import get_cli_log_file_path
from tldw_chatbook.Logging_Config import configure_application_logging
from tldw_chatbook.Utils.app_shutdown import (
    register_running_app,
    unregister_running_app,
)


class EarlyApp:
    # The shape app_entry.initialize_early_logging configures logging with.
    app_config = {"general": {"log_level": "INFO"}}
    _rich_log_handler = None

    def query_one(self, *args, **kwargs):
        raise QueryError("no UI before the app runs")


configure_application_logging(EarlyApp())
lib = logging.getLogger("third_party.lib")


def on_worker_thread(message):
    thread = threading.Thread(target=lambda: lib.error(message))
    thread.start()
    thread.join()


class Probe(App):
    # TldwCli's order: register in on_mount, unregister last in on_unmount.
    def on_mount(self):
        register_running_app(self)
        on_worker_thread("unmount-probe mounted worker-thread error")
        self.set_timer(0.05, self.exit)

    def on_unmount(self):
        # Pool shutdowns and thread stops log from here in TldwCli.
        on_worker_thread("unmount-probe unmounting worker-thread error")
        # A callback on the UI loop that carries no active app.
        contextvars.Context().run(
            lib.error, "unmount-probe unmounting main-thread error"
        )
        unregister_running_app(self)


asyncio.run(Probe().run_async(headless=True))

for handler in logging.getLogger().handlers:
    handler.flush()
try:
    log_file = str(get_cli_log_file_path())
except Exception:
    log_file = None  # the file-sink-disabled run's configured name is invalid
sys.stdout.write(
    json.dumps(
        {
            "log_file": log_file,
            "handlers": [type(h).__name__ for h in logging.getLogger().handlers],
        }
    )
)
"""

_SERVE_PROBE = r"""
import asyncio
import json
import logging
import sys
import threading

from loguru import logger as loguru_logger
from textual.css.query import QueryError

from tldw_chatbook.config import get_cli_log_file_path
from tldw_chatbook.Logging_Config import (
    configure_application_logging,
    mark_console_as_server,
)
from tldw_chatbook.Utils.app_shutdown import (
    register_running_app,
    unregister_running_app,
)


class EarlyApp:
    # The shape app_entry.initialize_early_logging configures logging with.
    # `tldw-cli --serve` runs it and then starts the server, never a TUI.
    app_config = {"general": {"log_level": "INFO"}}
    _rich_log_handler = None

    def query_one(self, *args, **kwargs):
        raise QueryError("the server process never runs a UI")


configure_application_logging(EarlyApp())
# What both --serve branches in app_entry.py do before run_web_server.
mark_console_as_server()
server_lib = logging.getLogger("textual-serve")


def records(tag):
    server_lib.warning("serve-probe %s stdlib warning", tag)
    server_lib.error("serve-probe %s stdlib error", tag)
    loguru_logger.warning("serve-probe {} loguru warning", tag)
    loguru_logger.error("serve-probe {} loguru error", tag)


async def in_loop(name):
    # aiohttp runs request handlers as tasks on the server loop (serve.py's
    # web.run_app), and textual-serve's app service logs from them.
    records(f"{name} task")
    loop = asyncio.get_running_loop()
    done = loop.create_future()

    def callback():
        records(f"{name} callback")
        done.set_result(None)

    loop.call_soon(callback)
    await done


def on_worker_thread(message, level=logging.ERROR):
    thread = threading.Thread(target=lambda: server_lib.log(level, message))
    thread.start()
    thread.join()


async def server_loop():
    await in_loop("server-loop")
    # A server's worker thread: an ERROR prints for the operator; a WARNING
    # goes to the log while the file sink writes it, the terminal otherwise.
    on_worker_thread("serve-probe server-worker-thread error")
    on_worker_thread("serve-probe server-worker-thread warning", logging.WARNING)


class StandInApp:
    # register_running_app records the app and the running loop; the handler
    # reads the app's Textual `is_running`, True while its message loop runs.
    is_running = True


async def app_owned_loop():
    # What TldwCli.on_mount does with its own loop (app.py).
    app = StandInApp()
    register_running_app(app)
    try:
        await in_loop("app-owned-loop")
        # A worker thread while a TUI owns the loop: never the terminal.
        on_worker_thread("serve-probe app-owned-worker-thread error")
    finally:
        unregister_running_app(app)


async def abandoned_registration():
    # An app whose unmount raised before it unregistered: its loop closes when
    # asyncio.run returns, and no TUI is drawing any more.
    register_running_app(StandInApp())


asyncio.run(server_loop())
asyncio.run(app_owned_loop())
asyncio.run(abandoned_registration())
on_worker_thread(
    "serve-probe after-closed-app-loop worker-thread warning", logging.WARNING
)

for handler in logging.getLogger().handlers:
    handler.flush()
try:
    log_file = str(get_cli_log_file_path())
except Exception:
    log_file = None  # the file-sink-disabled run's configured name is invalid
sys.stdout.write(
    json.dumps(
        {
            "log_file": log_file,
            "handlers": [type(h).__name__ for h in logging.getLogger().handlers],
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


class ServeProbeResult(NamedTuple):
    """What one serve-probe run left on the terminal and in the log."""

    stderr: str
    """The child's fd 2: the operator's terminal."""
    log_text: str | None
    """The private log file, or None when the file sink was disabled."""
    handlers: list[str]
    """The root logger's handler classes at the end of the run."""


def _run_child(
    script: str,
    home: Path,
    *,
    verbose: bool = False,
    config_text: str | None = None,
    extra_env: dict[str, str] | None = None,
) -> tuple[str, dict]:
    """Run ``script`` in a child with an isolated profile.

    Args:
        script: The child's source.
        home: The child's HOME; its config lives beneath it.
        verbose: Set ``TLDW_VERBOSE_STARTUP=1``.
        config_text: Written to the child's config file before it starts.
        extra_env: Probe switches added to the child's environment.

    Returns:
        The child's stderr and the JSON report it printed last on stdout.
    """
    # Drops TLDW_VERBOSE_STARTUP and TLDW_CONFIG_PATH with the rest, and a
    # developer shell's TEXTUAL* switches (e.g. TEXTUAL=devtools), which would
    # change how the probe's app runs; TEXTUAL_LOG is set again below.
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("XDG_", "TLDW_", "TEXTUAL"))
    }
    env["HOME"] = str(home)
    config_path = home / ".config" / "tldw_cli" / "config.toml"
    env["TLDW_CONFIG_PATH"] = str(config_path)
    env["PYTHON_KEYRING_BACKEND"] = "keyring.backends.null.Keyring"
    env["TEXTUAL_LOG"] = str(home / "textual.log")
    if verbose:
        env["TLDW_VERBOSE_STARTUP"] = "1"
    env.update(extra_env or {})
    if config_text is not None:
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(config_text, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    return result.stderr, json.loads(result.stdout.strip().splitlines()[-1])


def _run_probe(home: Path, *, verbose: bool = False) -> ProbeResult:
    """Run the TUI probe in a child with an isolated profile.

    Returns:
        Where the child's records went.
    """
    stderr, report = _run_child(_PROBE, home, verbose=verbose)
    log_file = Path(report["log_file"])
    assert log_file.is_relative_to(home), log_file
    return ProbeResult(
        stderr=stderr,
        log_text=log_file.read_text(encoding="utf-8"),
        captured=report["captured_prints"],
        textual_log=(home / "textual.log").read_text(encoding="utf-8"),
    )


def _run_serve_probe(home: Path, *, config_text: str | None = None) -> ServeProbeResult:
    """Run the ``--serve``-shaped probe in a child with an isolated profile.

    Returns:
        Where the child's records went.
    """
    return _run_report_probe(_SERVE_PROBE, home, config_text=config_text)


def _run_report_probe(
    script: str,
    home: Path,
    *,
    config_text: str | None = None,
    verbose: bool = False,
    extra_env: dict[str, str] | None = None,
) -> ServeProbeResult:
    """Run a probe that reports its log file and root handlers.

    Returns:
        Where the child's records went.
    """
    stderr, report = _run_child(
        script, home, config_text=config_text, verbose=verbose, extra_env=extra_env
    )
    log_text = None
    if report["log_file"] is not None:
        log_file = Path(report["log_file"])
        assert log_file.is_relative_to(home), log_file
        log_text = log_file.read_text(encoding="utf-8")
    return ServeProbeResult(
        stderr=stderr, log_text=log_text, handlers=report["handlers"]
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


def test_verbose_startup_still_echoes_pre_tui_records(tmp_path) -> None:
    """TLDW_VERBOSE_STARTUP=1 still shows everything on the pre-TUI terminal
    (TASK-21147), worker-thread records included (code review item 3: RED on
    ae886a8959, which dropped the pre-TUI worker records); records from a
    running TUI stay off it either way."""
    probe = _run_probe(tmp_path, verbose=True)
    assert "Logging setup complete." in probe.stderr  # an INFO record
    assert "echo-probe pre-tui main-thread warning" in probe.stderr
    for record in (
        "echo-probe pre-tui-raw-thread warning",
        "echo-probe pre-tui-raw-thread error",
    ):
        assert probe.stderr.count(record) == 1, probe.stderr[-2000:]
        assert record in probe.log_text
    for record in TUI_RECORDS:
        assert record not in probe.stderr
        assert record not in probe.captured
        assert record in probe.log_text


@pytest.fixture(scope="module")
def serve_probe(tmp_path_factory) -> ServeProbeResult:
    """The ``--serve``-shaped probe with the private file sink installed."""
    return _run_serve_probe(tmp_path_factory.mktemp("serve-home"))


@pytest.fixture(scope="module")
def serve_probe_without_file_sink(tmp_path_factory) -> ServeProbeResult:
    """The same probe with the private file sink disabled.

    An invalid configured log filename makes ``_configure_private_file_logging``
    take its real "File logging disabled: persistent sink setup failed" branch,
    the one an unsafe target or ``RecoveryRequired`` also takes.
    """
    return _run_serve_probe(
        tmp_path_factory.mktemp("serve-no-sink-home"), config_text=NO_FILE_SINK_CONFIG
    )


@pytest.mark.parametrize("record", SERVE_LOOP_RECORDS)
def test_serve_loop_record_reaches_the_terminal(serve_probe, record) -> None:
    """g14-r2-1 (a): ``--serve`` runs no TUI, so a main-thread WARNING or
    ERROR logged inside its server loop prints on the operator's terminal,
    once. RED on the round-r1 rule, which dropped every main-thread record
    inside any running loop."""
    assert serve_probe.stderr.count(record) == 1, serve_probe.stderr[-2000:]


@pytest.mark.parametrize("record", SERVE_LOOP_RECORDS)
def test_serve_loop_record_still_reaches_the_log(serve_probe, record) -> None:
    """Printing it does not take it out of the private log."""
    assert serve_probe.log_text is not None
    assert record in serve_probe.log_text


@pytest.mark.parametrize("record", APP_OWNED_LOOP_RECORDS)
def test_app_owned_loop_record_stays_off_the_terminal(serve_probe, record) -> None:
    """g14-r2-1 (b): the same records, logged while a registered app owns the
    running loop, do not print; they still reach the log. This is the rule
    that keeps a worker's ``run_coroutine_threadsafe`` hand-off off the TUI
    (review round r1, F1); the TUI probe covers it with a real Textual app."""
    assert record not in serve_probe.stderr, serve_probe.stderr[-2000:]
    assert serve_probe.log_text is not None
    assert record in serve_probe.log_text


@pytest.mark.parametrize(
    "record",
    (
        "serve-probe server-worker-thread warning",
        "serve-probe app-owned-worker-thread error",
        "serve-probe after-closed-app-loop worker-thread warning",
    ),
)
def test_worker_thread_record_goes_to_the_log_only_with_a_file_sink(
    serve_probe, record
) -> None:
    """With the private file sink installed, a worker-thread record below
    ERROR goes to the log only outside a TUI (TASK-34100.13's direction for
    pre-TUI notices), and any worker-thread record does while a TUI draws."""
    assert record not in serve_probe.stderr
    assert serve_probe.log_text is not None
    assert record in serve_probe.log_text


@pytest.mark.parametrize(
    "record",
    (
        "serve-probe server-worker-thread warning",
        "serve-probe after-closed-app-loop worker-thread warning",
    ),
)
def test_worker_thread_record_prints_without_a_file_sink_or_a_tui(
    serve_probe_without_file_sink, record
) -> None:
    """g14-r2 (d): with no private file sink and no TUI owning a loop, the
    terminal is a worker-thread record's only sink, so it prints once (AC #2:
    nothing is silently dropped). That includes a registration left behind by
    an app whose loop has since closed. RED on the unconditional
    worker-thread drop (fff374c939)."""
    stderr = serve_probe_without_file_sink.stderr
    assert stderr.count(record) == 1, stderr[-2000:]


def test_worker_thread_record_never_prints_over_a_tui_even_without_a_file_sink(
    serve_probe_without_file_sink,
) -> None:
    """While an app owns the running loop, a worker-thread record stays off
    the terminal even with no file sink (AC #1): printing it is exactly the
    stray text over the tab bar this task removed. The server flag the probe
    sets does not override that either."""
    record = "serve-probe app-owned-worker-thread error"
    assert record not in serve_probe_without_file_sink.stderr


def test_serve_probe_file_sink_is_really_disabled(
    serve_probe_without_file_sink,
) -> None:
    """Control for the test below: the sink really did not install."""
    probe = serve_probe_without_file_sink
    assert "File logging disabled: persistent sink setup failed" in probe.stderr
    assert "PrivateRotatingFileHandler" not in probe.handlers
    assert probe.log_text is None


@pytest.mark.parametrize("record", SERVE_LOOP_RECORDS)
def test_serve_loop_record_reaches_the_terminal_without_a_file_sink(
    serve_probe_without_file_sink, record
) -> None:
    """g14-r2-1 (c): with the private file sink disabled, the terminal is the
    only sink a ``--serve`` record has. Dropping it there would lose it
    without a trace (AC #2). RED on the round-r1 rule."""
    stderr = serve_probe_without_file_sink.stderr
    assert stderr.count(record) == 1, stderr[-2000:]


@pytest.fixture(scope="module")
def unmount_probe(tmp_path_factory) -> ServeProbeResult:
    """A Textual app that logs from its ``on_unmount``, file sink installed."""
    return _run_report_probe(_UNMOUNT_PROBE, tmp_path_factory.mktemp("unmount-home"))


@pytest.fixture(scope="module")
def unmount_probe_without_file_sink(tmp_path_factory) -> ServeProbeResult:
    """The same app with the private file sink disabled."""
    return _run_report_probe(
        _UNMOUNT_PROBE,
        tmp_path_factory.mktemp("unmount-no-sink-home"),
        config_text=NO_FILE_SINK_CONFIG,
    )


@pytest.mark.parametrize("record", UNMOUNT_RECORDS)
def test_unmount_record_prints_once_without_a_file_sink(
    unmount_probe_without_file_sink, record
) -> None:
    """Code review item 1: ``on_unmount`` runs after Textual has left
    application mode, while the app is still registered. No TUI is drawing,
    so with no file sink the terminal is the record's only sink. RED on
    ae886a8959, which treated loop registration as "a TUI is drawing" and
    dropped both."""
    probe = unmount_probe_without_file_sink
    assert "PrivateRotatingFileHandler" not in probe.handlers
    assert probe.stderr.count(record) == 1, probe.stderr[-2000:]


def test_unmount_main_thread_record_prints_once_with_a_file_sink(
    unmount_probe,
) -> None:
    """A main-thread record with no active app after the TUI has gone prints,
    like any main-thread record outside a TUI, and still reaches the log."""
    record = "unmount-probe unmounting main-thread error"
    assert unmount_probe.stderr.count(record) == 1, unmount_probe.stderr[-2000:]
    assert unmount_probe.log_text is not None
    assert record in unmount_probe.log_text


def test_unmount_worker_record_goes_to_the_log_only_with_a_file_sink(
    unmount_probe,
) -> None:
    """With the file sink installed, a worker-thread record outside a TUI goes
    to the log only (TASK-34100.13's direction)."""
    record = "unmount-probe unmounting worker-thread error"
    assert record not in unmount_probe.stderr
    assert unmount_probe.log_text is not None
    assert record in unmount_probe.log_text


@pytest.mark.parametrize("sink", ("with", "without"))
def test_mounted_worker_record_never_prints(
    unmount_probe, unmount_probe_without_file_sink, sink
) -> None:
    """Guard: while the app runs, a worker-thread record stays off the
    terminal, file sink or not (headless Textual would forward a captured
    print to fd 2, so a print would show here)."""
    probe = unmount_probe if sink == "with" else unmount_probe_without_file_sink
    assert "unmount-probe mounted worker-thread error" not in probe.stderr


@pytest.fixture(scope="module")
def worker_probe_file_level_error(tmp_path_factory) -> ServeProbeResult:
    """Pre-TUI worker records with ``[logging] file_log_level = "ERROR"``."""
    return _run_report_probe(
        _WORKER_PROBE,
        tmp_path_factory.mktemp("worker-file-error-home"),
        config_text='[logging]\nfile_log_level = "ERROR"\n',
    )


@pytest.fixture(scope="module")
def worker_probe_maintenance_closed(tmp_path_factory) -> ServeProbeResult:
    """Pre-TUI worker records while storage maintenance holds the file sink."""
    return _run_report_probe(
        _WORKER_PROBE,
        tmp_path_factory.mktemp("worker-maintenance-home"),
        extra_env={"PROBE_MAINTENANCE_CLOSE": "1"},
    )


def test_worker_record_the_file_sink_filters_out_prints(
    worker_probe_file_level_error,
) -> None:
    """Code review item 2: a file sink set to ERROR will not write a WARNING,
    so for that WARNING the terminal is the only sink and it prints once.
    RED on ae886a8959, which counted any installed file sink and dropped it."""
    probe = worker_probe_file_level_error
    record = WORKER_PROBE_RECORDS["warning"]
    assert probe.stderr.count(record) == 1, probe.stderr[-2000:]
    assert probe.log_text is not None
    assert record not in probe.log_text  # the control: the sink really filtered it


def test_worker_record_the_file_sink_accepts_goes_to_the_log_only(
    worker_probe_file_level_error,
) -> None:
    """The ERROR the same sink does write still goes to the log only."""
    probe = worker_probe_file_level_error
    record = WORKER_PROBE_RECORDS["error"]
    assert record not in probe.stderr
    assert probe.log_text is not None
    assert record in probe.log_text


@pytest.mark.parametrize("level", ("warning", "error"))
def test_worker_record_prints_while_maintenance_holds_the_file_sink(
    worker_probe_maintenance_closed, level
) -> None:
    """A maintenance-closed sink writes nothing (``PrivateRotatingFileHandler.
    emit`` relies on "the logger's other installed sinks"), so it counts as
    absent and the record prints once. RED on ae886a8959."""
    probe = worker_probe_maintenance_closed
    record = WORKER_PROBE_RECORDS[level]
    assert probe.stderr.count(record) == 1, probe.stderr[-2000:]
    assert probe.log_text is not None
    assert record not in probe.log_text  # the control: the sink was closed


@pytest.fixture(scope="module")
def worker_probe_verbose(tmp_path_factory) -> ServeProbeResult:
    """Pre-TUI worker records under ``TLDW_VERBOSE_STARTUP=1``."""
    return _run_report_probe(
        _WORKER_PROBE, tmp_path_factory.mktemp("worker-verbose-home"), verbose=True
    )


@pytest.mark.parametrize("level", ("info", "warning", "error"))
def test_verbose_startup_echoes_pre_tui_worker_records(
    worker_probe_verbose, level
) -> None:
    """Code review item 3: verbose startup shows everything before the TUI,
    worker-thread INFO included, once each; the log keeps them too. RED on
    ae886a8959."""
    probe = worker_probe_verbose
    record = WORKER_PROBE_RECORDS[level]
    assert probe.stderr.count(record) == 1, probe.stderr[-2000:]
    assert probe.log_text is not None
    assert record in probe.log_text


@pytest.mark.parametrize("sink", ("with", "without"))
def test_serve_worker_thread_error_prints_once(
    serve_probe, serve_probe_without_file_sink, sink
) -> None:
    """Code review item 4: a server's operator watches its terminal, so in
    the ``--serve`` shape a worker-thread ERROR prints once whatever thread
    raised it, and still reaches the log when the sink is installed."""
    probe = serve_probe if sink == "with" else serve_probe_without_file_sink
    record = "serve-probe server-worker-thread error"
    assert probe.stderr.count(record) == 1, probe.stderr[-2000:]
    if sink == "with":
        assert probe.log_text is not None
        assert record in probe.log_text


_SERVE_ENTRY_COMMAND = r"""
import json
import logging
import sys
import threading

ENTRY = sys.argv[1]
sys.argv = ["tldw-cli", "--serve", "--host", "127.0.0.1", "--port", "8941"]
from tldw_chatbook.Utils.startup_logging import quiet_startup_stderr

quiet_startup_stderr()
from loguru import logger as loguru_logger

from tldw_chatbook import app_entry
from tldw_chatbook.Web_Server import serve

# Never rebuild the tracked CSS bundle from a test child.
app_entry._generated_css_is_stale = lambda _root: (False, "test")


def fake_run_web_server(**_kwargs):
    # Only the server itself is stood in: a worker thread of the served
    # process logs, as an executor job in the aiohttp loop would.
    def work():
        logging.getLogger("aiohttp.server").error("serve-entry worker stdlib error")
        loguru_logger.error("serve-entry worker loguru error")
        logging.getLogger("aiohttp.server").warning("serve-entry worker warning")

    thread = threading.Thread(target=work)
    thread.start()
    thread.join()


serve.check_web_server_available = lambda: True
serve.run_web_server = fake_run_web_server
if ENTRY == "tldw-cli":
    from tldw_chatbook import cli

    cli.main_cli_runner()
else:  # python -m tldw_chatbook.app --serve
    try:
        app_entry._run_module_main()
    except SystemExit as exit_:
        assert exit_.code in (0, None), exit_.code

from tldw_chatbook.config import get_cli_log_file_path

for handler in logging.getLogger().handlers:
    handler.flush()
sys.stdout.write(
    "\n"
    + json.dumps(
        {
            "log_file": str(get_cli_log_file_path()),
            "handlers": [type(h).__name__ for h in logging.getLogger().handlers],
        }
    )
)
"""


@pytest.mark.parametrize("entry", ("tldw-cli", "python -m tldw_chatbook.app"))
def test_serve_entry_prints_worker_thread_errors(tmp_path, entry) -> None:
    """Code review item 4, through the real entry: both ``--serve`` branches
    in app_entry.py mark the console as a server's before the server starts
    (only ``run_web_server`` is stood in). A worker-thread ERROR, stdlib or
    loguru, prints once; a worker-thread WARNING stays in the log only.
    RED on ae886a8959."""
    stderr, report = _run_child(
        _SERVE_ENTRY_COMMAND.replace("sys.argv[1]", repr(entry)), tmp_path
    )
    log_text = Path(report["log_file"]).read_text(encoding="utf-8")
    for record in ("serve-entry worker stdlib error", "serve-entry worker loguru error"):
        assert stderr.count(record) == 1, stderr[-3000:]
        assert record in log_text
    assert "serve-entry worker warning" not in stderr
    assert "serve-entry worker warning" in log_text


def test_probe_child_ignores_the_developers_textual_settings(
    monkeypatch, tmp_path
) -> None:
    """Code review item 5: a developer shell's ``TEXTUAL=devtools`` (or any
    ``TEXTUAL*`` switch) would change how the probe's app runs. The child
    sees only the ``TEXTUAL_LOG`` the probe sets itself. RED on ae886a8959,
    which stripped only ``TLDW_*`` and ``XDG_*``."""
    monkeypatch.setenv("TEXTUAL", "devtools,debug")
    monkeypatch.setenv("TEXTUAL_DRIVER", "textual.drivers.headless_driver:HeadlessDriver")
    script = (
        "import json, os, sys\n"
        "sys.stdout.write(json.dumps(sorted(k for k in os.environ"
        " if k.startswith('TEXTUAL'))))\n"
    )
    _stderr, report = _run_child(script, tmp_path)
    assert report == ["TEXTUAL_LOG"]
