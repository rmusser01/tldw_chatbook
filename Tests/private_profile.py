"""Opt-in full-app tests whose selected profile owns one interpreter lifetime."""

import asyncio
import contextlib
import inspect
import os
import signal
import sys
import threading
import time
import traceback

# The XML comes only from the selected pytest child in its private directory.
import xml.etree.ElementTree as ET  # nosec B405
from functools import partial, wraps
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Generator

import pytest
from pytest_timeout import _get_item_settings, get_env_settings, is_debugging

_CHILD_NODE = "TLDW_TEST_PRIVATE_PROFILE_NODE"
_CHILD_STACKS = "TLDW_TEST_PRIVATE_PROFILE_STACKS"
_NO_CHILD_FAILURE = (
    "(the child's JUnit report records no failure or error; see the log tail)"
)
#: How much later the parent's own pytest-timeout fires, so that the child's
#: fires first (TASK-34789). They used to be equal and the parent's clock starts
#: first, so a hung child was only ever a bare parent timeout with the child's
#: log unread. The child keeps the whole budget the test had (a little more:
#: its start-up no longer counts against it), so this takes nothing from a
#: passing test; the slowest passing private-profile test in 189 CI logs took
#: 127.1 s of its 180 s. A hung test is reported up to this much later than the
#: lane's --timeout, by the child's own timeout, which names what was left of
#: the parent's armed timer (the lane's value less the parent's own setup:
#: about ">179.98s" in a 180 s lane, not rounded down). The lead covers the
#: child's start-up (5-7 s in CI) and its report, and is kept short because a
#: hung child that cannot exit costs its CI job about budget + lead (UI shard 3
#: runs within 2 minutes of its 20-minute cap). Should the parent's own timeout
#: still fire, it names the lane's value.
_CHILD_LEAD_SECONDS = 20.0
#: What the parent keeps of its own limit to end a child that is still running
#: and report it, before the parent's pytest-timeout would fire instead.
_PARENT_RESERVE_SECONDS = 5.0
#: The child's test coroutine while it runs, for ``_note_stacks``.
_awaiting = None
#: Characters one stack dump may take. A child writes one at each of its own
#: timeouts (they repeat, TASK-41029) and one at the parent's ask; the parent
#: ends it by its own limit, so a 180 s lane quotes two or three.
_DUMP_LIMIT = 16_000
#: Innermost frames kept of one thread's stack.
_STACK_FRAMES = 60


def is_private_profile_child(request: pytest.FixtureRequest) -> bool:
    """Recognize only the exact opted-in case selected by its parent test."""
    return os.environ.get(_CHILD_NODE) == request.node.nodeid and getattr(
        request.function, "_private_profile_test", False
    )


def _child_failure_report(report: Path) -> str:
    """The child's own failure/error text from its JUnit XML, if it wrote one.

    The log tail alone is often teardown noise (DEBUG SQL lines), which left
    the failing assertion out of the parent's message entirely. A report with
    no failure/error element (exit 5: the child selected nothing) says so,
    rather than leaving a blank section before the tail.
    """
    try:
        cases = list(ET.parse(report).iter("testcase"))  # nosec B314
    except (OSError, ET.ParseError):
        return "(the child wrote no JUnit report)"
    quoted = "\n".join(
        f"--- child {element.tag}: {element.get('message', '')}\n{element.text or ''}"
        for case in cases
        for element in case
        if element.tag in ("failure", "error")
    )
    return quoted or _NO_CHILD_FAILURE


def _child_finished(report: Path) -> bool:
    """Whether the child's session ended: pytest writes the JUnit report then.

    A hung test or teardown has not got that far, so this never takes one for
    a child that was only exiting.
    """
    try:
        return any(True for _ in ET.parse(report).iter("testcase"))  # nosec B314
    except (OSError, ET.ParseError):
        return False


def _extend_own_alarm(armed: float) -> float:
    """Move the parent's own pytest-timeout ``_CHILD_LEAD_SECONDS`` later.

    pytest-timeout's signal method keeps its deadline only in ITIMER_REAL, and
    cancels the timer whatever its value when the test ends. Its thread method
    (Windows; a test off the main thread) arms no itimer and is left alone.

    Args:
        armed: Seconds left on ITIMER_REAL; 0 when it is not armed.

    Returns:
        The lead given, or 0.0 when the parent's limit did not move.
    """
    if armed <= 0 or not callable(signal.getsignal(signal.SIGALRM)):
        return 0.0
    # Keep the repeat ``pytest_timeout_set_timer`` arms (TASK-41029).
    repeat = signal.getitimer(signal.ITIMER_REAL)[1]
    signal.setitimer(signal.ITIMER_REAL, armed + _CHILD_LEAD_SECONDS, repeat)
    return _CHILD_LEAD_SECONDS


def _child_deadlines(budget: float, lead: float) -> tuple[float, float | None]:
    """The child's ``--timeout`` and how long the parent waits for the child.

    Args:
        budget: Seconds left of the test's own timeout; 0 for none.
        lead: How far the parent's own limit moved later; 0 for not at all.

    Returns:
        The child keeps the whole budget. Where the parent's limit moved, the
        parent waits until ``_PARENT_RESERVE_SECONDS`` before the moved limit;
        where it did not, it waits as it always did (``None``: no limit).
    """
    if budget <= 0:
        return 0.0, None
    if not lead:
        return budget, budget
    return budget, budget + lead - _PARENT_RESERVE_SECONDS


def _stacks_text(reason: str) -> str:
    """Every thread's stack and the test's chain of awaits, bounded.

    The main thread and the await chain come first; threads with the same
    stack share one header naming them all. Past ``_DUMP_LIMIT`` the rest is
    cut, with a note saying how much.

    Args:
        reason: Why the stacks are taken, for the dump's header.

    Returns:
        The dump.
    """
    names = {thread.ident: thread.name for thread in threading.enumerate()}
    main = threading.main_thread().ident
    groups: dict[str, list[str]] = {}
    for ident, frame in sorted(
        sys._current_frames().items(), key=lambda item: item[0] != main
    ):
        stack = "".join(traceback.format_stack(frame, _STACK_FRAMES))
        groups.setdefault(stack, []).append(names.get(ident, str(ident)))
    chain = []
    awaiting = _awaiting
    while awaiting is not None:
        frame = getattr(awaiting, "cr_frame", None)
        if frame is not None:
            chain.extend(traceback.format_stack(frame))
        awaiting = getattr(awaiting, "cr_await", None)
    parts = [f"--- stacks {reason}\n"]
    for index, (stack, threads) in enumerate(groups.items()):
        if len(threads) == 1:
            parts.append(f"--- thread {threads[0]}\n")
        else:
            parts.append(f"--- {len(threads)} threads: {', '.join(threads)}\n")
        parts.append(stack)
        if index == 0:  # the main thread
            parts.append("--- the test, outermost await first\n")
            parts.extend(chain)
    text = "".join(parts)
    if len(text) <= _DUMP_LIMIT:
        return text
    cut = len(text) - _DUMP_LIMIT
    return f"{text[:_DUMP_LIMIT]}\n--- {cut} more characters of this dump cut\n"


def _note_stacks(path: str, reason: str) -> None:
    """In the child: append ``_stacks_text`` to the file the parent quotes.

    Runs when the child's own pytest-timeout fires and when the parent asks
    (SIGUSR1). pytest-timeout raises into the event loop, so its report cannot
    say where an async test was waiting, and its thread dump goes through
    pytest's capture, where a child that then cannot finish loses it.
    """
    with open(path, "a", encoding="utf-8", errors="replace") as output:
        output.write(_stacks_text(reason))


def _answer_the_parent(path: str, *_signal) -> None:
    """SIGUSR1 in a child: the parent is about to end it; say where it is."""
    with contextlib.suppress(Exception):
        _note_stacks(path, "when the parent asked")


#: The child's stacks file, read once at import: a test may replace os.environ.
_STACKS_PATH = os.environ.get(_CHILD_STACKS) if _CHILD_NODE in os.environ else None
if (
    _STACKS_PATH
    and hasattr(signal, "SIGUSR1")
    and threading.current_thread() is threading.main_thread()
):
    # From import, during collection: a child asked while a fixture hangs, or
    # one under pytest-timeout's thread method, answers instead of dying of
    # the signal's default action.
    signal.signal(signal.SIGUSR1, partial(_answer_the_parent, _STACKS_PATH))


async def _exited_within(process, seconds: float | None) -> bool:
    """Whether the child exits by itself within ``seconds`` (``None``: wait)."""
    try:
        await asyncio.wait_for(process.wait(), seconds)
    except TimeoutError:
        return False
    return True


def private_profile_test(function):
    """Run the original case under pytest after selecting a fresh profile."""

    @wraps(function)
    async def wrapped(*args, **kwargs):
        global _awaiting
        request = kwargs["request"]
        if is_private_profile_child(request):
            # pytest-timeout's signal method, where there is one (not Windows).
            own_timeout = (
                signal.getsignal(signal.SIGALRM) if hasattr(signal, "SIGALRM") else None
            )
            if _STACKS_PATH and callable(own_timeout):

                def note_then_time_out(signum, frame):
                    __tracebackhide__ = True
                    with contextlib.suppress(Exception):
                        _note_stacks(_STACKS_PATH, "when its own timeout fired")
                    own_timeout(signum, frame)

                # pytest-timeout resets SIGALRM itself when the test ends.
                signal.signal(signal.SIGALRM, note_then_time_out)
            result = function(*args, **kwargs)
            if not inspect.isawaitable(result):
                return result
            _awaiting = result
            try:
                return await result
            finally:
                _awaiting = None
        if _CHILD_NODE in os.environ:
            pytest.fail("private profile child node changed")
        work = request.getfixturevalue("tmp_path") / "private-profile-process"
        work.mkdir(mode=0o700)
        profile = work / "profile"
        profile.mkdir(mode=0o700)
        environment = dict(os.environ)
        environment.update(
            TLDW_TEST_PRIVATE_PROFILE_NODE=request.node.nodeid,
            TLDW_TEST_CONFIG_ROOT=str(profile),
            HOME=str(profile / "home"),
            USERPROFILE=str(profile / "home"),
            XDG_CONFIG_HOME=str(profile / "config"),
            XDG_DATA_HOME=str(profile / "data"),
            TLDW_CONFIG_PATH=str(profile / "config" / "config.toml"),
            PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        )
        for name in (
            "TLDW_TEST_CONFIG_ROOT_OWNER",
            "PYTEST_XDIST_WORKER",
            "PYTEST_XDIST_WORKER_COUNT",
            "PYTEST_ADDOPTS",
        ):
            environment.pop(name, None)
        marker = request.node.get_closest_marker("timeout")
        timeout = marker.args[0] if marker and marker.args else None
        if timeout is None and marker:
            timeout = marker.kwargs.get("timeout")
        if timeout is None:
            timeout = get_env_settings(request.config).timeout
        timeout = float(timeout or 0)
        # The signal method arms ITIMER_REAL for this test: what is left of it
        # is the real budget, setup already having spent some.
        armed = (
            signal.getitimer(signal.ITIMER_REAL)[0]
            if hasattr(signal, "getitimer")
            else 0.0
        )
        child_timeout, wait = _child_deadlines(
            min(armed or timeout, timeout),
            # A test with no timeout of its own leaves any armed timer alone.
            _extend_own_alarm(armed) if timeout > 0 else 0.0,
        )
        report = work / "pytest.xml"
        log = work / "pytest.log"
        stacks = work / "stacks.txt"
        environment[_CHILD_STACKS] = str(stacks)
        coverage_plugin = request.config.pluginmanager.getplugin("_cov")
        coverage_controller = getattr(coverage_plugin, "cov_controller", None)
        coverage_args = []
        coverage_file = work / ".coverage"
        if coverage_controller is not None:
            # Keep each child's data private; the parent retains its report gate.
            environment["COVERAGE_FILE"] = str(coverage_file)
            for name in tuple(environment):
                if name.startswith("COV_CORE_"):
                    environment.pop(name)
            coverage_args = [
                "-p",
                "pytest_cov.plugin",
                "--cov-report=",
                "--cov-fail-under=0",
            ]
            sources = coverage_controller.cov_source
            coverage_args += (
                [f"--cov={source}" for source in sources] if sources else ["--cov"]
            )
            config_file = coverage_controller.cov.config.config_file
            if config_file:
                coverage_args += [f"--cov-config={config_file}"]
            if coverage_controller.cov.config.branch:
                coverage_args += ["--cov-branch"]
            if coverage_plugin.options.cov_context:
                coverage_args += [
                    f"--cov-context={coverage_plugin.options.cov_context}"
                ]
        with log.open("w") as output:
            process = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "pytest",
                request.node.nodeid,
                "-p",
                "pytest_asyncio.plugin",
                "-p",
                "pytest_timeout",
                "-q",
                f"--timeout={child_timeout}",
                f"--basetemp={work / 'pytest'}",
                f"--junitxml={report}",
                *(
                    ["--storage-lease-guard"]
                    if request.config.getoption("--storage-lease-guard", default=False)
                    else []
                ),
                # The child applies the xfail marks, so it must see --runxfail.
                *(
                    ["--runxfail"]
                    if getattr(request.config.option, "runxfail", False)
                    else []
                ),
                *coverage_args,
                cwd=Path(__file__).resolve().parents[1],
                env=environment,
                stdout=output,
                stderr=asyncio.subprocess.STDOUT,
            )
            try:
                exited = await _exited_within(process, wait)
                asked = not exited and hasattr(signal, "SIGUSR1")
                if asked:
                    # Past its own limit and still running (a teardown or an
                    # exit that cannot finish): ask where before ending it.
                    # Half the reserve for its dump leaves half for the kill
                    # and this report, before the parent's own limit.
                    with contextlib.suppress(ProcessLookupError):
                        process.send_signal(signal.SIGUSR1)
                    await _exited_within(process, _PARENT_RESERVE_SECONDS / 2)
            finally:
                killed = process.returncode is None
                if killed:
                    process.kill()
                    await process.wait()
        if coverage_controller is not None and coverage_file.is_file():
            # pytest-cov combines parallel files for serial and xdist reports.
            parent_file = Path(
                coverage_controller.topdir, coverage_controller.cov.config.data_file
            ).resolve()
            with NamedTemporaryFile(
                prefix=parent_file.name + ".", dir=parent_file.parent, delete=False
            ) as output:
                output.write(coverage_file.read_bytes())
        if process.returncode:
            if exited:
                ending = ""
            elif killed:
                ending = f"(killed: still running after {wait:.0f}s"
                ending += "; asked for its stacks first)\n" if asked else ")\n"
            elif (
                asked
                and process.returncode == -signal.SIGUSR1
                and _child_finished(report)
            ):
                # Its session had ended and interpreter shutdown had already
                # put the handler back to the default (TASK-35027).
                ending = (
                    f"(still running after {wait:.0f}s; its test had ended "
                    "and it was exiting when the ask for its stacks ended it)\n"
                )
            elif asked and process.returncode == -signal.SIGUSR1:
                # No handler yet (still starting up, or the module imported
                # off the main thread): the signal's default action ended it.
                ending = (
                    f"(still running after {wait:.0f}s; ended by the ask for "
                    "its stacks before it could answer)\n"
                )
            elif asked:
                ending = (
                    f"(still running after {wait:.0f}s; asked for its stacks, "
                    "it then exited by itself)\n"
                )
            else:
                # Exited by itself just as the wait ended, before any ask
                # (and always so where there is no SIGUSR1, e.g. Windows).
                ending = f"(exited by itself just after the {wait:.0f}s wait ended)\n"
            dumps = (
                stacks.read_text(encoding="utf-8", errors="replace")
                if stacks.is_file()
                else ""
            )
            pytest.fail(
                f"{log}\n"
                + ending
                + f"{_child_failure_report(report)}\n"
                + (f"--- child stacks at its deadline ---\n{dumps}" if dumps else "")
                + "--- child log tail ---\n"
                # A kill can land between two writes of one character.
                + log.read_text(encoding="utf-8", errors="replace")[-16000:]
            )
        if coverage_controller is not None and not coverage_file.is_file():
            pytest.fail(f"private profile child did not produce coverage: {log}")
        # Parse our child's local pytest output, never externally supplied XML.
        cases = list(ET.parse(report).iter("testcase"))  # nosec B314
        if len(cases) != 1 or cases[0].get("name") != request.node.name:
            pytest.fail(
                f"private profile child did not execute its exact case: {report}"
            )
        if any(cases[0].find(kind) is not None for kind in ("failure", "error")):
            pytest.fail(
                f"private profile child did not pass its original case: {report}"
            )
        skipped = cases[0].find("skipped")
        if skipped is not None:
            message = skipped.get("message", "original private-profile case skipped")
            # The child applies this case's xfail mark, so raises= and strict
            # are checked there against the real failure; its expected failure
            # is this case's xfail, not a skip (TASK-47114). The parent carries
            # the same mark and calls pytest.fail when the child fails or
            # XPASSes, so those stay failures only while raises= cannot match
            # Failed: pytest_collection_modifyitems below refuses any mark
            # that could.
            marked = request.node.get_closest_marker("xfail") is not None
            if skipped.get("type") == "pytest.xfail" and marked:
                pytest.xfail(message)
            pytest.skip(message)

    wrapped._private_profile_test = True
    return wrapped


#: Each refused case's refusal, set at collection on an xdist worker.
_REFUSAL = pytest.StashKey[str]()
_REFUSAL_RULE = (
    "xfail on a private_profile_test needs raises= naming only the child's own "
    "failure. Refused: raises= unset or not an exception type; object, "
    "BaseException, OutcomeException or pytest.fail.Exception (Failed); a "
    "RaisesExc with no type (match= or check= only); a tuple holding any of "
    "these; a RaisesGroup with allow_unwrapped=True around any of these"
)


def _can_match_failed(raises: Any) -> bool:
    """Whether an xfail ``raises=`` could accept the parent's ``pytest.fail``.

    A value this cannot read counts as able to. ``raises=()`` never matches
    anything, so it is allowed: it only turns every failure into a failure.
    """
    if isinstance(raises, pytest.RaisesGroup):
        # A bare exception matches only through allow_unwrapped's one member.
        return raises.allow_unwrapped and _can_match_failed(
            raises.expected_exceptions[0]
        )
    if isinstance(raises, pytest.RaisesExc):
        kinds = raises.expected_exceptions
        # No type (match= or check= only) accepts any exception.
        return not kinds or any(issubclass(pytest.fail.Exception, k) for k in kinds)
    if isinstance(raises, type):
        raises = (raises,)
    if not isinstance(raises, tuple):
        return True  # unset, or a value pytest cannot test an exception against
    return any(
        not isinstance(kind, type) or issubclass(pytest.fail.Exception, kind)
        for kind in raises
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]):
    """Refuse an xfail mark that would hide a private-profile child's outcome.

    The parent runs the case under the same marks and calls ``pytest.fail``
    when its child fails or XPASSes strictly. A mark whose ``raises=`` could
    match ``Failed`` turns that into the parent's XFAIL. A check inside the
    call would be swallowed by the same mark, so it is made here (TASK-47114).
    Tests/conftest.py calls this from its own hook, so a ``--noconftest`` run
    has no check.

    Marks are checked by presence: ``xfail(False, ...)`` and ``run=False``
    are refused too. This runs before ``-k``/``-m`` deselection, so a refused
    case stops a serial run even when it would not have been selected (an
    xdist run fails only the refused cases it runs). A
    ``raises=`` naming another exception the parent itself can raise (such
    as ``ET.ParseError``, ``OSError`` or ``KeyError``) could still swallow
    that; name the child's own failure, with ``match=``.

    Raises:
        pytest.UsageError: naming every refused case, in a serial run. An xdist
            worker's UsageError never reaches the controller's output, so
            there each refused case fails at setup instead
            (``pytest_runtest_makereport``).
    """
    refused = [
        item
        for item in items
        if getattr(getattr(item, "function", None), "_private_profile_test", False)
        and any(
            _can_match_failed(mark.kwargs.get("raises"))
            for mark in item.iter_markers("xfail")
        )
    ]
    if not refused:
        return
    if not hasattr(config, "workerinput"):
        nodes = ", ".join(item.nodeid for item in refused)
        raise pytest.UsageError(f"{_REFUSAL_RULE}: {nodes}")
    for item in refused:
        item.stash[_REFUSAL] = f"{_REFUSAL_RULE}: {item.nodeid}"


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo):
    """Fail a refused case at setup, after the xfail plugin has had its say.

    The outermost wrapper, so no xfail mark can turn this back into an XFAIL;
    the failed setup also keeps the case's call from running.

    Limits: the setup's own outcome is decided before this runs, so tmpdir
    records it as passed (which matters only under
    ``tmp_path_retention_policy="failed"``), and ``--pdb`` stops on a refused
    ``run=False`` case's [NOTRUN] before this reports it.
    """
    report = yield
    refusal = item.stash.get(_REFUSAL, None)
    if refusal is not None and call.when == "setup":
        if report.longrepr:
            # Keep what the setup reported: a real error, or [NOTRUN].
            refusal = f"{refusal}\n{report.longrepr}"
        report.outcome = "failed"
        report.longrepr = refusal
        if hasattr(report, "wasxfail"):
            # Else the session does not count the failure, and exits 0.
            del report.wasxfail
    return report


@pytest.hookimpl(trylast=True)
def pytest_exception_interact(node, call, report):
    """Keep the timeout armed for the phases after a failure (TASK-41135).

    pytest-timeout 2.4 cancels its timer in this hook, which pytest calls on
    every setup or call failure, not only under ``--pdb``, so a fixture
    teardown that hung after a failed test had no timeout at all. Re-arm it.
    ``pytest_timeout_set_timer`` below makes the re-armed SIGALRM timer repeat,
    because its first expiry only fails the finalizer it interrupts
    (pytest-asyncio's loop close then waited forever on a task that outlives
    cancellation), and keeps the backstop's deadline from the first arming.
    Tests/conftest.py registers both; Tests/CI/test_pytest_timeout_rearm.py
    pins them.
    """
    if not isinstance(node, pytest.Item) or report.when == "teardown":
        return
    if node.config.getvalue("usepdb"):
        return
    settings = _get_item_settings(node)
    if not settings.timeout or settings.func_only:
        return
    hooks = node.config.pluginmanager.hook
    # pytest-timeout's own hook has cancelled it already; cancelling again is
    # a no-op that keeps a thread-method timer from ever running twice.
    hooks.pytest_timeout_cancel_timer(item=node)
    node._tldw_timeout_rearm = True
    try:
        hooks.pytest_timeout_set_timer(item=node, settings=settings)
    finally:
        node._tldw_timeout_rearm = False


#: How many of its own timeouts a test may run, counted from its first arming,
#: before its process is ended (TASK-41029); a failure's re-arm does not
#: restart the count. A call that times out at T has had one SIGALRM try, and
#: its teardown gets the next one plus half a timeout to unwind. After an
#: ordinary failure late in the first T, the re-armed alarms come T after the
#: failure, so the teardown may get only one SIGALRM try before the backstop
#: ends the process by name.
_BACKSTOP_TIMEOUTS = 2.5


def _is_main_thread_debugging() -> bool:
    """Return True when a debugger is active process-wide or tracing MainThread.

    ``pytest_timeout.is_debugging()`` checks ``sys.gettrace()`` on the calling
    thread, which misses a debugger trace function installed only on the test's
    main thread when called from the backstop timer thread.

    Returns:
        True if process-wide debugger detection fires or any frame on the main
        thread has an active debugger ``f_trace`` callback (as recognized by
        ``pytest_timeout.is_debugging``); False otherwise.
    """
    if is_debugging():
        return True
    main_ident = threading.main_thread().ident
    if main_ident is None:
        return False
    frame = sys._current_frames().get(main_ident)
    while frame is not None:
        if frame.f_trace is not None and is_debugging(frame.f_trace):
            return True
        frame = frame.f_back
    return False


def _end_the_hung_test(
    item: pytest.Item,
    settings: Any,
    after: float,
    state_lock: Any = None,
    state: dict[str, bool] | None = None,
) -> None:
    """Last resort for a test its SIGALRM failures did not end (TASK-41029).

    Runs on a timer thread, so it needs nothing from the blocked main thread.
    It names the test, writes every thread's stack to the real stderr and ends
    the process. Under xdist the controller then reports the item as the one
    its worker crashed on and starts another worker, instead of waiting on an
    idle one for hours.

    ``os._exit`` skips everything a normal exit runs: the main thread's
    ``finally`` blocks (a private-profile parent's child kill among them),
    session-fixture finalizers, ``pytest_sessionfinish`` (which removes the
    owned ``tldw_test_config_*`` root and runs the real-profile session check),
    ``atexit`` handlers (``real_profile_guard``'s sandbox removal and late
    refusal report) and the JUnit, JSON and coverage output. Under xdist the
    controller keeps the session's report and sandbox, and only the dead
    worker's coverage and fixtures are lost. A run without xdist loses its
    whole report, leaves its ``tldw_test_config_*`` root, and orphans children
    as a SIGKILL would. That is the cost TASK-22062 recorded against the
    thread method, now paid only by a test no repeated timeout could end.

    Args:
        item: The test still running.
        settings: Its pytest-timeout settings.
        after: Seconds since its timeout was first armed.
        state_lock: Optional lock shared with ``cancel_both`` to serialize
            cancellation against committing to process exit.
        state: Optional mutable dict carrying ``{"cancelled": bool}`` guarded
            by ``state_lock``.
    """
    if not settings.disable_debugger_detection and _is_main_thread_debugging():
        return
    if state_lock is not None and state is not None:
        with state_lock:
            if state["cancelled"]:
                return
    text = (
        f"\n+++ Timeout backstop: {item.nodeid} still running {after:.0f}s after "
        f"its {settings.timeout:g}s timeout was first armed; its SIGALRM failures "
        "did not end it (TASK-41029)\n" + _stacks_text("at the timeout backstop")
    )

    def _commit_exit() -> None:
        with contextlib.suppress(Exception):
            capture = item.config.pluginmanager.getplugin("capturemanager")
            if capture is not None:
                capture.suspend_global_capture(in_=True)
        with contextlib.suppress(OSError):
            os.write(2, text.encode("utf-8", "replace"))
        os._exit(1)

    if state_lock is not None and state is not None:
        with state_lock:
            if state["cancelled"]:
                return
            _commit_exit()
    else:
        _commit_exit()


@pytest.hookimpl(wrapper=True, optionalhook=True)
def pytest_timeout_set_timer(
    item: pytest.Item, settings: Any
) -> Generator[None, object, object]:
    """Repeat the SIGALRM failure, and back it with a thread (TASK-41029).

    pytest-timeout's signal method raises its failure once, wherever the main
    thread is. In an asyncio task that is not the test's, that task dies and
    the test waits on; in code that waits again on its way out (a thread
    pool's exit join), the wait goes on. Either way the test was then blocked
    with no timer left, and an xdist worker sat idle for hours. The failure
    now repeats every ``timeout`` seconds until pytest-timeout cancels it, and
    a test still running ``_BACKSTOP_TIMEOUTS`` of them after its first arming
    is ended by ``_end_the_hung_test``; ``pytest_exception_interact``'s re-arm
    keeps that deadline. A ``@private_profile_test`` gets at least its
    timeout plus its child's lead (``_CHILD_LEAD_SECONDS``) and the parent's
    reserve, since its parent waits that long for the child. The thread method
    ends the process itself at the timeout and is left alone. It acts wherever
    this module is a plugin: ``-p Tests.private_profile``, or the import in
    ``Tests/conftest.py``. ``Tests/CI/test_pytest_timeout_rearm.py`` pins it.

    Args:
        item: The pytest item whose timeout is being armed.
        settings: pytest-timeout's resolved settings for ``item`` (``method``,
            ``timeout``, ``disable_debugger_detection``).
    """
    armed = yield
    if (
        settings.method != "signal"
        or threading.current_thread() is not threading.main_thread()
    ):
        return armed
    signal.setitimer(signal.ITIMER_REAL, settings.timeout, settings.timeout)
    limit = settings.timeout * _BACKSTOP_TIMEOUTS
    if getattr(getattr(item, "function", None), "_private_profile_test", False):
        limit = max(
            limit, settings.timeout + _CHILD_LEAD_SECONDS + _PARENT_RESERVE_SECONDS
        )
    now = time.monotonic()
    first = getattr(item, "_tldw_timeout_first_armed", None)
    if first is None or not getattr(item, "_tldw_timeout_rearm", False):
        first = item._tldw_timeout_first_armed = now
    state_lock = threading.Lock()
    state = {"cancelled": False}
    backstop = threading.Timer(
        max(0.0, first + limit - now),
        _end_the_hung_test,
        (item, settings, limit, state_lock, state),
    )
    backstop.daemon = True
    backstop.name = f"timeout backstop {item.nodeid}"
    backstop.start()
    cancel = getattr(item, "cancel_timeout", None)

    def cancel_both() -> None:
        with state_lock:
            state["cancelled"] = True
        backstop.cancel()
        if cancel is not None:
            cancel()

    item.cancel_timeout = cancel_both
    return armed
