"""A private-profile child that overruns says where it was (TASK-34789).

``private_profile_test`` gave the child its parent's own timeout, and the
parent's clock starts first: six UI Fast Lane runs of one hung child ended as
a bare parent timeout, the child's log unread. The parent's own limit now
moves later, so the child stops first and writes its stacks to a file the
parent quotes; a child that still cannot finish is asked once more and ended
before the parent's moved limit.

Real pytest children cover deadlines and lease-census inheritance. Other cases
use a bare interpreter standing in for the child, or a direct call.
"""

import asyncio
import functools
import os
import re
import signal
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from _pytest import outcomes  # the original xfail, which --runxfail no-ops

from Tests import private_profile
from Tests.private_profile import (
    _CHILD_NODE,
    _CHILD_STACKS,
    _child_deadlines,
    private_profile_test,
)

#: What the parent test arms its own timer at for the real child.
_CHILD_LIMIT = 2.0
#: Where a stand-in child says it is in place for its parent's ask.
_READY = "TLDW_TEST_PRIVATE_PROFILE_CHILD_READY"


def test_the_child_keeps_its_budget_and_the_parent_waits_for_it():
    # The UI Fast Lane limit, with the parent's own limit moved 20 s later:
    # the child keeps all 180 s, the parent waits until 5 s before 200 s.
    assert private_profile._CHILD_LEAD_SECONDS == 20.0
    assert _child_deadlines(180.0, 20.0) == (180.0, 195.0)
    # A limit that could not move (thread method, Windows): as before.
    assert _child_deadlines(180.0, 0.0) == (180.0, 180.0)
    assert _child_deadlines(0.0, 20.0) == (0.0, None)
    # Nothing armed: the parent's limit is not touched.
    assert private_profile._extend_own_alarm(0.0) == 0.0


def _stuck_worker(release: threading.Event) -> None:
    release.wait()


async def _waits_on_the_worker() -> None:
    await asyncio.Event().wait()


async def test_a_dump_groups_identical_stacks_and_keeps_its_head_within_its_bound(
    monkeypatch,
):
    """40 threads in the same wait share one header; the main thread and the
    await chain lead the dump, and the bound cuts what follows them."""
    release, entered = threading.Event(), threading.Semaphore(0)

    def stuck() -> None:
        entered.release()
        release.wait()

    threads = [
        threading.Thread(target=stuck, name=f"zq-same-{n}", daemon=True)
        for n in range(40)
    ]
    for thread in threads:
        thread.start()
    for _ in threads:
        entered.acquire()
    task = asyncio.create_task(_waits_on_the_worker())
    await asyncio.sleep(0)
    monkeypatch.setattr(private_profile, "_awaiting", task.get_coro())
    try:
        for _ in range(100):  # until each worker has gone from release() to wait()
            text = private_profile._stacks_text("in a test")
            if "--- 40 threads: zq-same-" in text:
                break
            await asyncio.sleep(0.01)
        assert text.startswith("--- stacks in a test\n--- thread MainThread\n")
        assert text.count("--- 40 threads: zq-same-") == 1
        assert "--- thread zq-same-" not in text
        head = text[: text.index("--- 40 threads: ")]
        assert (
            "await asyncio.Event().wait()"
            in head.split("--- the test, outermost await first")[1]
        )

        monkeypatch.setattr(private_profile, "_DUMP_LIMIT", len(head) + 100)
        bounded = private_profile._stacks_text("in a test")
    finally:
        release.set()
        task.cancel()
    assert bounded.endswith(" more characters of this dump cut\n")
    assert "await asyncio.Event().wait()" in bounded
    assert len(bounded) < len(head) + 200


def test_a_dump_that_fails_when_asked_is_swallowed(tmp_path):
    """Review of #3091, item 4c: under SIGUSR1 a dump that raises (here its
    file is a directory) must not raise into whatever the child was doing."""
    private_profile._answer_the_parent(str(tmp_path))


def _as_parent(request, tmp_path, child, marker=None):
    """A parent-side request for ``child``, as pytest would hand its wrapper."""
    module = request.node.nodeid.rsplit("::", 1)[0]
    return SimpleNamespace(
        node=SimpleNamespace(
            nodeid=f"{module}::{child.__name__}",
            name=child.__name__,
            get_closest_marker=lambda name: (
                marker if marker and marker.name == name else None
            ),
        ),
        function=child,
        config=request.config,
        getfixturevalue=lambda _name: tmp_path,
    )


class _OwnTimer:
    """Arm this test's own ITIMER_REAL, as pytest-timeout would, then restore."""

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self.fired = []

    def __enter__(self):
        self._handler = signal.getsignal(signal.SIGALRM)
        self._left = signal.getitimer(signal.ITIMER_REAL)[0]
        signal.signal(signal.SIGALRM, lambda *_: self.fired.append(True))
        signal.setitimer(signal.ITIMER_REAL, self.seconds)
        return self

    def __exit__(self, *_exc):
        signal.setitimer(signal.ITIMER_REAL, self._left)
        handler = self._handler
        signal.signal(signal.SIGALRM, signal.SIG_DFL if handler is None else handler)


def _watch_the_spawn(monkeypatch, seen, script=None):
    """Record the child's command and this test's timer at the spawn; with a
    ``script``, run that in a bare interpreter instead of the child."""
    spawn = asyncio.create_subprocess_exec

    async def spawned(*command, **options):
        seen["command"] = command
        if hasattr(signal, "getitimer"):
            seen["alarm"] = signal.getitimer(signal.ITIMER_REAL)[0]
        if script is None:
            return await spawn(*command, **options)
        return await spawn(sys.executable, "-c", script, **options)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawned)


def _child_timeout(seen) -> str:
    flags = [arg for arg in seen["command"] if arg.startswith("--timeout=")]
    assert len(flags) == 1
    return flags[0].removeprefix("--timeout=")


# --- the one real child ------------------------------------------------------


@pytest.mark.skipif(_CHILD_NODE not in os.environ, reason="the child of the next test")
# No limit of its own: the parent's --timeout applies, around the call only.
@pytest.mark.timeout(func_only=True)
@private_profile_test
async def test_child_whose_worker_never_answers(request, monkeypatch):
    threading.Thread(
        target=_stuck_worker,
        args=(threading.Event(),),
        name="zq-stuck-worker",
        daemon=True,
    ).start()
    monkeypatch.setattr(os, "environ", {})  # the dump's path survives this
    # Installed at import and still in place once the test body runs: nothing
    # the app or a plugin loads in between has replaced it (review of #3091).
    assert isinstance(signal.getsignal(signal.SIGUSR1), functools.partial)
    await _waits_on_the_worker()


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="POSIX signals")
async def test_a_hung_child_fails_its_parent_with_its_own_timeout_and_stacks(
    request, tmp_path, monkeypatch
):
    """A real child, hung in an await behind a stuck thread, with this test's
    own timer armed at 2 s.

    The child's --timeout is what was left of that timer (review of #3091,
    items 5a and 5c); the parent's timer was moved later by the lead before
    the child started, and never fired; the parent's failure quotes the
    child's own timeout and the stacks it wrote at it: the main thread, the
    await chain and the stuck thread, although the test replaced os.environ
    (item 4a).
    """
    seen = {}
    _watch_the_spawn(monkeypatch, seen)
    # The parent's wait is the child's limit plus the lead, less the reserve.
    # At the real 20 s lead that is 17 s from the spawn, which a loaded
    # machine can use up before the child's own 2 s timeout fires; a longer
    # lead costs nothing when the child stops in time (review of #3091).
    monkeypatch.setattr(private_profile, "_CHILD_LEAD_SECONDS", 60.0)
    child = test_child_whose_worker_never_answers

    with (
        _OwnTimer(_CHILD_LIMIT) as timer,
        pytest.raises(pytest.fail.Exception) as failure,
    ):
        await child(request=_as_parent(request, tmp_path, child))

    budget = _child_timeout(seen)
    assert _CHILD_LIMIT - 0.5 < float(budget) <= _CHILD_LIMIT
    moved = _CHILD_LIMIT + private_profile._CHILD_LEAD_SECONDS
    assert moved - 0.5 < seen["alarm"] <= moved
    assert not timer.fired
    text = str(failure.value)
    assert f"Timeout (>{budget}s) from pytest-timeout" in text
    assert "(killed" not in text and "(still running" not in text
    assert "--- child stacks at its deadline ---\n" in text
    stacks = text.split("--- child stacks at its deadline ---\n")[1]
    stacks = stacks.split("--- child log tail ---")[0]
    assert stacks.startswith("--- stacks when its own timeout fired\n")
    assert "--- thread MainThread" in stacks
    assert "--- thread zq-stuck-worker" in stacks and "release.wait()" in stacks
    awaits = stacks.split("--- the test, outermost await first")[1]
    assert "await _waits_on_the_worker()" in awaits
    assert "await asyncio.Event().wait()" in awaits


# --- bare interpreters standing in for the child -----------------------------


def _ask_once_the_child_is_ready(monkeypatch, tmp_path) -> None:
    """The parent asks a tenth of a second after its child says it is in place,
    and gives it half a second to answer.

    A fixed deadline would ask some runs before the stand-in had installed
    what the test is about.
    """
    ready = tmp_path / "ready"
    monkeypatch.setenv(_READY, str(ready))
    real = private_profile._exited_within
    waits = []

    async def exited_within(process, seconds):
        if not waits:  # the parent's deadline wait
            for _ in range(1200):  # at most 60 s of start-up
                if ready.exists() or process.returncode is not None:
                    break
                await asyncio.sleep(0.05)
        waits.append(seconds)
        return await real(process, seconds)

    monkeypatch.setattr(private_profile, "_exited_within", exited_within)
    monkeypatch.setattr(
        private_profile, "_child_deadlines", lambda _budget, _lead: (600.0, 0.1)
    )
    monkeypatch.setattr(private_profile, "_PARENT_RESERVE_SECONDS", 1.0)


#: Answers the ask with the real handler, which importing Tests.private_profile
#: installs by itself (no wrapper, no pytest-timeout: whatever the timeout
#: method, and before any fixture or test body), then cannot finish.
_ANSWERS_THEN_HANGS = """
import asyncio, os, pathlib
from Tests import private_profile

async def _hangs():
    pathlib.Path(os.environ[{ready!r}]).touch()
    await asyncio.sleep(60)  # at most 60 s: a parent ended mid-test leaves no orphan

async def main():
    task = asyncio.ensure_future(_hangs())
    private_profile._awaiting = task.get_coro()
    print("zq-child-log-line", flush=True)
    await task

asyncio.run(main())
"""


@pytest.mark.skipif(not hasattr(signal, "SIGUSR1"), reason="POSIX signals")
async def test_a_child_that_cannot_finish_is_asked_then_ended_before_the_parents_limit(
    request, tmp_path, monkeypatch
):
    """The parent's own wait: a child that never exits is asked for its stacks
    with a real SIGUSR1, answers through the handler installed at import
    (review of #3091, items 4b and 5b), and is ended and reported."""
    _ask_once_the_child_is_ready(monkeypatch, tmp_path)
    _watch_the_spawn(monkeypatch, {}, _ANSWERS_THEN_HANGS.format(ready=_READY))
    child = test_child_whose_worker_never_answers
    started = asyncio.get_running_loop().time()

    with pytest.raises(pytest.fail.Exception) as failure:
        await child(request=_as_parent(request, tmp_path, child))

    assert asyncio.get_running_loop().time() - started < 30
    text = str(failure.value)
    assert "(killed: still running after 0s; asked for its stacks first)" in text
    assert "(the child wrote no JUnit report)" in text
    assert "zq-child-log-line" in text
    assert "--- child stacks at its deadline ---\n" in text
    stacks = text.split("--- child stacks at its deadline ---\n")[1]
    assert stacks.startswith("--- stacks when the parent asked\n--- thread MainThread")
    # A -c script has no source lines to show; its frame names the coroutine.
    awaits = stacks.split("--- the test, outermost await first")[1]
    assert ", in _hangs\n" in awaits


_EXITS_ONCE_ASKED = """
import os, pathlib, signal, time
def asked(*_):
    with open(os.environ[{stacks!r}], "a") as output:
        output.write("zq-asked\\n")
    os._exit(1)
signal.signal(signal.SIGUSR1, asked)
pathlib.Path(os.environ[{ready!r}]).touch()
for _ in range(1200):  # at most 60 s
    time.sleep(0.05)
"""


@pytest.mark.skipif(not hasattr(signal, "SIGUSR1"), reason="POSIX signals")
async def test_a_child_that_exits_once_asked_is_not_reported_as_killed(
    request, tmp_path, monkeypatch
):
    _ask_once_the_child_is_ready(monkeypatch, tmp_path)
    script = _EXITS_ONCE_ASKED.format(stacks=_CHILD_STACKS, ready=_READY)
    _watch_the_spawn(monkeypatch, {}, script)
    child = test_child_whose_worker_never_answers

    with pytest.raises(pytest.fail.Exception) as failure:
        await child(request=_as_parent(request, tmp_path, child))

    text = str(failure.value)
    assert "(killed" not in text
    assert "asked for its stacks, it then exited by itself)" in text
    assert "--- child stacks at its deadline ---\nzq-asked" in text


_HAS_NO_HANDLER = """
import os, pathlib, time
pathlib.Path(os.environ[{ready!r}]).touch()
for _ in range(1200):  # at most 60 s
    time.sleep(0.05)
"""


@pytest.mark.skipif(not hasattr(signal, "SIGUSR1"), reason="POSIX signals")
async def test_a_child_ended_by_the_ask_itself_is_reported_as_such(
    request, tmp_path, monkeypatch
):
    """Review of #3091, round 2, item R3: with no handler installed yet, the
    ask's default action ends the child; that is not exiting by itself."""
    _ask_once_the_child_is_ready(monkeypatch, tmp_path)
    _watch_the_spawn(monkeypatch, {}, _HAS_NO_HANDLER.format(ready=_READY))
    child = test_child_whose_worker_never_answers

    with pytest.raises(pytest.fail.Exception) as failure:
        await child(request=_as_parent(request, tmp_path, child))

    text = str(failure.value)
    assert "ended by the ask for its stacks before it could answer)" in text
    assert "exited by itself" not in text and "(killed" not in text
    assert "was exiting" not in text


#: Has written its JUnit report (its session ended), then has its SIGUSR1
#: handler put back to the default, as interpreter shutdown does, and is
#: still running when the parent asks.
_EXITING_ONCE_REPORTED = """
import os, pathlib, signal, time
pathlib.Path({report!r}).write_text(
    '<testsuites><testsuite><testcase classname="zq" name="zq"/></testsuite></testsuites>'
)
signal.signal(signal.SIGUSR1, signal.SIG_DFL)
pathlib.Path(os.environ[{ready!r}]).touch()
for _ in range(1200):  # at most 60 s
    time.sleep(0.05)
"""


@pytest.mark.skipif(not hasattr(signal, "SIGUSR1"), reason="POSIX signals")
async def test_a_child_ended_by_the_ask_while_exiting_is_reported_as_exiting(
    request, tmp_path, monkeypatch
):
    """TASK-35027: the default action ending a child whose session had ended
    is a slow exit, not a child still starting up."""
    _ask_once_the_child_is_ready(monkeypatch, tmp_path)
    report = tmp_path / "private-profile-process" / "pytest.xml"
    script = _EXITING_ONCE_REPORTED.format(report=str(report), ready=_READY)
    _watch_the_spawn(monkeypatch, {}, script)
    child = test_child_whose_worker_never_answers

    with pytest.raises(pytest.fail.Exception) as failure:
        await child(request=_as_parent(request, tmp_path, child))

    text = str(failure.value)
    assert (
        "its test had ended and it was exiting when the ask for its stacks "
        "ended it)" in text
    )
    assert "before it could answer" not in text and "(killed" not in text


#: Ends its log one byte into a two-byte character, as a kill between two
#: buffered writes can.
_CUT_MID_CHARACTER = """
import sys
sys.stdout.buffer.write("zq-cut-r\u00e9".encode()[:-1])
sys.stdout.flush()
raise SystemExit(3)
"""


async def test_a_log_cut_inside_a_character_is_still_reported(
    request, tmp_path, monkeypatch
):
    """Review of #3091, round 2, item R4: the log tail is decoded leniently,
    so a truncated character cannot replace the whole report."""
    _watch_the_spawn(monkeypatch, {}, _CUT_MID_CHARACTER)
    child = test_child_whose_worker_never_answers

    with pytest.raises(pytest.fail.Exception) as failure:
        await child(request=_as_parent(request, tmp_path, child))

    assert "--- child log tail ---\nzq-cut-r\ufffd" in str(failure.value)


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="POSIX signals")
async def test_a_test_without_a_timeout_moves_no_timer(request, tmp_path, monkeypatch):
    """Review of #3091, round 2, nit R-N3: with no timeout of its own, the
    wrapper leaves an itimer someone else armed where it was."""
    seen = {}
    _watch_the_spawn(monkeypatch, seen, "raise SystemExit(3)")
    child = test_child_whose_worker_never_answers
    no_timeout = SimpleNamespace(name="timeout", args=(0,), kwargs={})

    with (
        _OwnTimer(100.0),
        pytest.raises(pytest.fail.Exception),
    ):
        await child(request=_as_parent(request, tmp_path, child, no_timeout))

    assert _child_timeout(seen) == "0.0"
    assert 95.0 < seen["alarm"] <= 100.0


@pytest.mark.parametrize(
    "selected,flag_count",
    [(False, 0), (True, 1), (None, 0)],
    ids=["off", "on", "undeclared"],
)
async def test_parent_storage_lease_guard_selection_reaches_child_command(
    request, tmp_path, monkeypatch, selected, flag_count
):
    seen = {}
    _watch_the_spawn(monkeypatch, seen, "raise SystemExit(3)")
    if selected is None:
        monkeypatch.delattr(request.config.option, "storage_lease_guard")
        with pytest.raises(ValueError, match="no option named"):
            request.config.getoption("--storage-lease-guard")
    else:
        monkeypatch.setattr(request.config.option, "storage_lease_guard", selected)
    child = test_child_whose_worker_never_answers
    with pytest.raises(pytest.fail.Exception):
        await child(request=_as_parent(request, tmp_path, child))
    assert seen["command"].count("--storage-lease-guard") == flag_count
    assert seen["command"][3].endswith("::test_child_whose_worker_never_answers")


@pytest.mark.skipif(_CHILD_NODE not in os.environ, reason="the child of the next test")
@private_profile_test
async def test_child_storage_lease_census(request):
    import atexit

    from tldw_chatbook.Backup_Recovery import storage_admission as storage

    expected = os.environ["TLDW_TEST_EXPECT_LEASE_GUARD"] == "1"
    assert request.config.getoption("--storage-lease-guard") is expected
    assert request.config.pluginmanager.hasplugin("storage-lease-guard") is expected
    outcome = os.environ["TLDW_TEST_LEASE_CENSUS_OUTCOME"]
    lease = storage.acquire_storage()
    try:
        assert lease in storage._live_leases
        if outcome.startswith("xfail"):
            pytest.xfail("zq-private-profile-body-xfail")
    finally:
        if outcome.endswith("leaked"):
            # Retain the real token through the child's teardown census only.
            atexit.register(lease.close)
        else:
            lease.close()


@pytest.mark.parametrize("guarded", [False, True], ids=["off", "on"])
@pytest.mark.parametrize("outcome", ["clean", "leaked", "xfail", "xfail_leaked"])
async def test_private_child_storage_census_enforces_the_parent_selection(
    request, tmp_path, monkeypatch, guarded, outcome
):
    monkeypatch.setattr(request.config.option, "storage_lease_guard", guarded)
    # Its child xfails; an outer --runxfail would reach it (TASK-47114).
    monkeypatch.setattr(request.config.option, "runxfail", False)
    monkeypatch.setenv("TLDW_TEST_EXPECT_LEASE_GUARD", "1" if guarded else "0")
    monkeypatch.setenv("TLDW_TEST_LEASE_CENSUS_OUTCOME", outcome)
    child = test_child_storage_lease_census
    parent = _as_parent(request, tmp_path, child)
    if guarded and outcome.endswith("leaked"):
        with pytest.raises(pytest.fail.Exception) as failure:
            await child(request=parent)
        text = str(failure.value)
        assert "--- child error:" in text
        assert "left 1 new live storage lease(s) open" in text
    elif outcome.startswith("xfail"):
        with pytest.raises(pytest.skip.Exception) as skipped:
            await child(request=parent)
        assert "zq-private-profile-body-xfail" in str(skipped.value)
    else:
        await child(request=parent)


_STRICT_XFAIL = pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="zq-marked-child-xfail"
)


@pytest.mark.skipif(_CHILD_NODE not in os.environ, reason="the child of the next test")
@_STRICT_XFAIL
@private_profile_test
async def test_child_under_a_strict_xfail_mark(request):
    outcome = os.environ["TLDW_TEST_MARKED_XFAIL_OUTCOME"]
    if outcome == "unrelated":
        raise LookupError("zq-unrelated-child-error")
    assert outcome == "passes"


@pytest.mark.parametrize("outcome", ["expected", "unrelated", "passes"])
async def test_a_marked_xfail_reports_the_childs_own_outcome(
    request, tmp_path, monkeypatch, outcome
):
    """A strict xfail mark is checked in the child, against the real failure.

    Its expected failure is the parent's xfail, not a skip. An error its
    raises= does not name, or a pass, fails the parent because raises= cannot
    match the parent's own pytest.fail; collection refuses a mark that could
    (the next test). TASK-47114.
    """
    monkeypatch.setenv("TLDW_TEST_MARKED_XFAIL_OUTCOME", outcome)
    # A parent without --runxfail: the child applies the mark, and an outer
    # --runxfail would reach it and make this process's pytest.xfail a no-op.
    monkeypatch.setattr(request.config.option, "runxfail", False)
    # pytest.xfail.Exception survives the no-op; the function itself does not,
    # so the original comes from the private module.
    monkeypatch.setattr(pytest, "xfail", outcomes.xfail)
    child = test_child_under_a_strict_xfail_mark
    parent = _as_parent(request, tmp_path, child, marker=_STRICT_XFAIL.mark)
    # A skip is caught too, so a child xfail reported as a skip fails here.
    with pytest.raises((pytest.fail.Exception, pytest.skip.Exception)) as raised:
        await child(request=parent)
    text = str(raised.value)
    if outcome == "expected":
        assert raised.type is pytest.xfail.Exception
        assert "zq-marked-child-xfail" in text
    else:
        assert raised.type is pytest.fail.Exception
        expected = {"unrelated": "zq-unrelated-child-error", "passes": "XPASS(strict)"}
        assert expected[outcome] in text


_MARKED_CASE = """
import pytest
from _pytest.outcomes import OutcomeException

from Tests.private_profile import private_profile_test


@pytest.mark.xfail(strict=True, reason="zq-collection"{raises})
{decorator}
async def test_marked(request):
    pass
"""


@pytest.mark.parametrize(
    "raises,private,refused",
    [
        ("", True, True),
        (", raises=object", True, True),
        (", raises=BaseException", True, True),
        (", raises=OutcomeException", True, True),
        (", raises=pytest.fail.Exception", True, True),
        (", raises='AssertionError'", True, True),
        (", raises=(KeyError, pytest.fail.Exception)", True, True),
        (", raises=pytest.RaisesExc(match='zq')", True, True),
        (", raises=pytest.RaisesExc(check=bool)", True, True),
        (
            ", raises=pytest.RaisesGroup(BaseException, allow_unwrapped=True)",
            True,
            True,
        ),
        (", raises=AssertionError", True, False),
        (", raises=(KeyError, AssertionError)", True, False),
        (", raises=()", True, False),
        (", raises=pytest.RaisesExc(KeyError, match='zq')", True, False),
        (", raises=pytest.RaisesGroup(KeyError, allow_unwrapped=True)", True, False),
        (", raises=pytest.RaisesGroup(BaseException)", True, False),
        ("", False, False),
    ],
    ids=[
        "unset",
        "object",
        "base-exception",
        "outcome-exception",
        "failed",
        "a-string",
        "tuple-with-failed",
        "untyped-raises-exc",
        "check-only-raises-exc",
        "unwrapped-group-of-base",
        "assertion",
        "tuple",
        "empty-tuple-never-matches",
        "typed-raises-exc",
        "unwrapped-group-of-key-error",
        "wrapped-group",
        "unset-not-private",
    ],
)
def test_an_xfail_that_could_hide_the_childs_outcome_is_a_usage_error(
    tmp_path, raises, private, refused
):
    """A mark whose raises= could match the parent's pytest.fail is refused at
    collection, where the mark cannot swallow the refusal (TASK-47114)."""
    case = _MARKED_CASE.format(
        raises=raises, decorator="@private_profile_test" if private else ""
    )
    (tmp_path / "test_marked.py").write_text(case, encoding="utf-8")
    environment = {
        name: value
        for name, value in os.environ.items()
        if name != "PYTEST_ADDOPTS" and not name.startswith("PYTEST_XDIST")
    }
    environment.update(
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        PYTHONPATH=str(Path(__file__).resolve().parents[2]),
    )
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
            "--collect-only",
            "-q",
            str(tmp_path / "test_marked.py"),
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
    )
    output = run.stdout + run.stderr
    if refused:
        assert run.returncode == pytest.ExitCode.USAGE_ERROR, output
        assert "needs raises= naming only the child's own failure" in output, output
        assert "test_marked.py::test_marked" in output, output
    else:
        assert run.returncode == pytest.ExitCode.OK, output
        assert "test_marked.py::test_marked" in output, output


def test_the_root_conftest_refuses_a_masking_xfail(request):
    """The suite's own hooks run the refusal: the pins above load
    Tests.private_profile with -p, which no real run does (TASK-47114).

    A serial run gets the UsageError; an xdist worker flags the case, and the
    root conftest's makereport wrapper fails it at setup.
    """
    root = Path(__file__).resolve().parents[1] / "conftest.py"
    conftest = next(
        plugin
        for plugin in request.config.pluginmanager.get_plugins()
        if Path(getattr(plugin, "__file__", "") or ".").resolve() == root
    )
    makereport = request.config.pluginmanager.hook.pytest_runtest_makereport
    assert any(
        impl.function is private_profile.pytest_runtest_makereport
        for impl in makereport.get_hookimpls()
    )

    async def case(request):
        pass

    unset = pytest.mark.xfail(strict=True, reason="zq-wiring").mark
    item = SimpleNamespace(
        nodeid="zq::case",
        function=private_profile_test(case),
        iter_markers=lambda name: [unset] if name == "xfail" else [],
        stash=pytest.Stash(),
    )
    options = SimpleNamespace(getoption=lambda *_args, **_kwargs: True)
    with pytest.raises(pytest.UsageError, match="zq::case"):
        conftest.pytest_collection_modifyitems(options, [item])
    worker = SimpleNamespace(getoption=options.getoption, workerinput={})
    conftest.pytest_collection_modifyitems(worker, [item])
    assert "zq::case" in item.stash[private_profile._REFUSAL]


def test_the_refusal_wrapper_is_outermost(request):
    """It runs after the skipping plugin's wrapper and every other one, so no
    xfail mark can turn its failed setup back into an XFAIL (TASK-47114)."""
    impls = request.config.pluginmanager.hook.pytest_runtest_makereport
    order = [impl.function for impl in impls.get_hookimpls()]
    ours = order.index(private_profile.pytest_runtest_makereport)
    skipping = next(
        i
        for i, impl in enumerate(impls.get_hookimpls())
        if impl.plugin_name == "skipping"
    )
    # pluggy calls the list from its end: the last wrapper is the outermost.
    assert ours > skipping
    assert ours == len(order) - 1, [f.__module__ for f in order]


_REFUSED_RUN = """
import pathlib

import pytest

RAN = pathlib.Path(__file__).parent / "ran"


@pytest.mark.xfail(run=False, reason="zq-notrun")
def test_not_run():
    (RAN / "not_run").touch()


@pytest.mark.xfail(strict=True, reason="zq-unset")
def test_unset():
    (RAN / "unset").touch()


# What @private_profile_test sets; the refusal reads only this.
test_not_run._private_profile_test = True
test_unset._private_profile_test = True
"""


def _run_refused(tmp_path, target):
    """Run the refused module's ``target`` under ``-n 1``."""
    environment = {
        name: value
        for name, value in os.environ.items()
        if name != "PYTEST_ADDOPTS" and not name.startswith("PYTEST_XDIST")
    }
    environment.update(
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        PYTHONPATH=str(Path(__file__).resolve().parents[2]),
    )
    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "xdist.plugin",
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
            "-n",
            "1",
            "-rA",
            target,
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=180,
    )
    return run, run.stdout + run.stderr


def test_an_xdist_worker_fails_each_refused_case_at_setup(tmp_path):
    """A worker cannot stop the run with a UsageError that reaches the output,
    so each refused case errors at setup, naming the rule and itself, and its
    body never runs (TASK-47114)."""
    pytest.importorskip("xdist")  # the PR fast lane installs no xdist (TASK-47690)
    (tmp_path / "ran").mkdir()
    (tmp_path / "test_refused.py").write_text(_REFUSED_RUN, encoding="utf-8")
    run, output = _run_refused(tmp_path, "test_refused.py")
    assert run.returncode == pytest.ExitCode.TESTS_FAILED, output
    for name in ("test_not_run", "test_unset"):
        assert f"ERROR at setup of {name}" in output, output
        after = output.split(f"ERROR at setup of {name}", 1)[1]
        section = re.split(r"\n[_=]", after, maxsplit=1)[0]
        assert "needs raises= naming only the child's own failure" in section
        assert f"test_refused.py::{name}" in section
        other = "test_unset" if name == "test_not_run" else "test_not_run"
        assert f"test_refused.py::{other}" not in section, section
    # Two setup errors and nothing else: no XFAIL, XPASS or pass.
    summary = re.findall(r"^=+ (.+) =+$", run.stdout, re.M)[-1]
    assert re.fullmatch(r"2 errors in [\d.]+s( \(.*\))?", summary), output
    assert sorted(path.name for path in (tmp_path / "ran").iterdir()) == []
    # Alone, the run=False case must fail the run too: a report left holding
    # the xfail plugin's wasxfail is not counted, and the run would exit 0.
    run, output = _run_refused(tmp_path, "test_refused.py::test_not_run")
    assert run.returncode == pytest.ExitCode.TESTS_FAILED, output


@pytest.mark.parametrize("runxfail,flag_count", [(False, 0), (True, 1)])
async def test_parent_runxfail_reaches_child_command(
    request, tmp_path, monkeypatch, runxfail, flag_count
):
    """The child applies the xfail marks, so --runxfail must reach it."""
    seen = {}
    _watch_the_spawn(monkeypatch, seen, "raise SystemExit(3)")
    monkeypatch.setattr(request.config.option, "runxfail", runxfail)
    child = test_child_whose_worker_never_answers
    with pytest.raises(pytest.fail.Exception):
        await child(request=_as_parent(request, tmp_path, child))
    assert seen["command"].count("--runxfail") == flag_count
