"""A hook's process tree is killed by Windows' own ``taskkill.exe`` (TASK-43170).

Run hooks use a Windows Job Object. The fallback kill sites use ``taskkill``. Started
by bare name, Windows looks for it in the directory of the running executable, then
in the process's current directory, and only then in the system directory. A
``taskkill.exe`` lying in the folder the app was started from would run instead.

The Windows tests plant a harmless stand-in (a copy of Windows' own ``whoami.exe``)
as ``taskkill.exe`` in the current directory and read, from every process the kill
starts, which program Windows loaded. They are skipped elsewhere: that search, and
``taskkill.exe``, are Windows' own. The tests after them drive the same two sites
against a simulated system directory and run on every system.

Neither site is reached by the shipped app on Windows at dev 3b7af8cd64: the hooks
v2 executor refuses a Windows launch before any process exists, and an
app-published Console runtime attaches native custody, which refuses the launch
where process groups are missing. The tests therefore enter each site the way its
own engine would after a launch, and say so where they do.
"""

from __future__ import annotations

import asyncio
import ntpath
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from Tests.Agents.hook_test_utils import trusted_hook_engine
from tldw_chatbook.Agents import run_hooks
from tldw_chatbook.Agents.hooks_v2 import command_executor
from tldw_chatbook.Agents.hooks_v2.ownership import HostProcessOwner
from tldw_chatbook.Agents.run_hooks import HookSpec, RunHooksConfig

windows_only = pytest.mark.skipif(
    sys.platform != "win32",
    reason=(
        "only Windows searches the current directory for a program named without "
        "a path, and only Windows has taskkill.exe"
    ),
)

#: Hook processes end on their own after this long, so a run in which the kill
#: fails cannot leave them behind for good.
_TREE_LIFETIME_S = 30
_CREATE_SUSPENDED = 0x00000004
_SYNCHRONIZE = 0x00100000
_PROCESS_TERMINATE = 0x0001
_WAIT_OBJECT_0 = 0
_MAX_PATH = 260


def _system32() -> Path:
    """The system directory as this test process's own environment names it.

    Deliberately not the product's source (a Win32 call): the two must agree on
    an ordinary machine, so the product cannot pass by agreeing with itself.
    """
    return Path(os.environ["SystemRoot"]) / "System32"


def _kernel32():
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.LPWSTR,
        ctypes.POINTER(wintypes.DWORD),
    ]
    kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
    kernel32.ResumeThread.argtypes = [wintypes.HANDLE]
    kernel32.ResumeThread.restype = wintypes.DWORD
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    kernel32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel32.TerminateProcess.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    return kernel32


def _image_of(kernel32, process_handle: int) -> str:
    import ctypes
    from ctypes import wintypes

    buffer = ctypes.create_unicode_buffer(32768)
    size = wintypes.DWORD(len(buffer))
    if not kernel32.QueryFullProcessImageNameW(
        process_handle, 0, buffer, ctypes.byref(size)
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    return buffer.value


@dataclass(frozen=True)
class _Started:
    """One process this test process started."""

    image: str
    command_line: str
    current_directory: str | None
    environment: dict[str, str] | None
    pid: int

    @property
    def is_taskkill(self) -> bool:
        return ntpath.basename(self.image).lower() == "taskkill.exe"


@contextmanager
def _recording_process_starts():
    """Record the program Windows loads for each process started in the block.

    ``subprocess`` and asyncio both start processes through
    ``_winapi.CreateProcess``. Each process is created suspended, asked for its
    own image path, and only then allowed to run. The answer is the kernel's, not
    a reading of the arguments, and it cannot be lost to a child that exits first
    (the image path of an exited process cannot be read: error 31, measured).
    """
    import _winapi

    kernel32 = _kernel32()
    create_process = _winapi.CreateProcess
    started: list[_Started] = []

    def recording_create_process(*arguments):
        arguments = list(arguments)
        arguments[5] |= _CREATE_SUSPENDED
        process, thread, pid, thread_id = create_process(*arguments)
        try:
            started.append(
                _Started(
                    image=_image_of(kernel32, int(process)),
                    command_line=str(arguments[1]),
                    current_directory=arguments[7],
                    environment=(None if arguments[6] is None else dict(arguments[6])),
                    pid=pid,
                )
            )
        finally:
            kernel32.ResumeThread(int(thread))
        return process, thread, pid, thread_id

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_winapi, "CreateProcess", recording_create_process)
        yield started


@dataclass(frozen=True)
class _Plant:
    path: Path
    started: list[_Started]


@pytest.fixture
def planted_taskkill(tmp_path_factory):
    """Plant a stand-in ``taskkill.exe`` in the current directory, and prove it bites.

    The control inside is what makes the tests below able to fail: with the
    stand-in in the current directory and ``NoDefaultCurrentDirectoryInExePath``
    absent (Git Bash and some launchers set it, which hides the fault), a start
    by bare name in THIS process must load the stand-in. Without that, "the
    stand-in did not run" would hold on any code.

    ``SystemDrive`` is removed too. Without it ``taskkill /F /T`` takes more
    than a second (measured), longer than both kill sites allow, so a kill
    that merely inherits this process's environment is cut off and the tree
    survives. The CI job that runs these tests strips the variable as well.

    The directory is a short one of its own, not ``tmp_path``: Windows cannot
    start a program whose full path reaches 260 characters (error 206,
    measured at 261), and ``tmp_path`` carries the test's long name.

    The patches end with this fixture, before the autouse teardowns run.
    """
    started_here = tmp_path_factory.mktemp("cwd")
    path = started_here / "taskkill.exe"
    assert len(str(path)) < _MAX_PATH, (
        f"the temporary directory is too deep ({len(str(path))} characters with "
        "the stand-in's name) for Windows to start a program from it; these "
        "tests need a shorter TEMP"
    )
    shutil.copyfile(_system32() / "whoami.exe", path)
    with pytest.MonkeyPatch.context() as patch, _recording_process_starts() as started:
        patch.chdir(started_here)
        patch.delenv("NoDefaultCurrentDirectoryInExePath", raising=False)
        patch.delenv("SystemDrive", raising=False)
        subprocess.run(
            ["taskkill", "/?"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=30,
        )
        assert len(started) == 1 and os.path.samefile(started[0].image, path), (
            "control failed: a bare-name start did not load the stand-in planted "
            f"in the current directory, so these tests could not fail: {started}"
        )
        started.clear()
        yield _Plant(path, started)


def _hook_with_a_child(pid_file: Path) -> tuple[str, ...]:
    """A hook command that starts a child; the child records its own pid.

    Run by the base interpreter, not a virtual environment's ``python.exe``: that
    one is a launcher with the real interpreter as its child, and what becomes of
    that child when the launcher is killed is the launcher's business, not the
    kill's. Here the tree is exactly hook -> child.
    """
    python = getattr(sys, "_base_executable", None) or sys.executable
    part = str(pid_file) + ".part"
    child = (
        "import os, time; "
        f"open({part!r}, 'w').write(str(os.getpid())); "
        f"os.replace({part!r}, {str(pid_file)!r}); "
        f"time.sleep({_TREE_LIFETIME_S})"
    )
    hook = (
        "import subprocess, sys, time; "
        f"subprocess.Popen([sys.executable, '-c', {child!r}]); "
        f"time.sleep({_TREE_LIFETIME_S})"
    )
    return (python, "-c", hook)


def _child_pid(pid_file: Path) -> int:
    deadline = time.monotonic() + _TREE_LIFETIME_S
    while not pid_file.exists():
        assert time.monotonic() < deadline, "the hook's child never started"
        time.sleep(0.01)
    return int(pid_file.read_text())


@contextmanager
def _watched(pid: int):
    """Hold the process open, so its exit is observed without trusting a pid."""
    import ctypes

    kernel32 = _kernel32()
    handle = kernel32.OpenProcess(_SYNCHRONIZE | _PROCESS_TERMINATE, False, pid)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())

    def exited_within(seconds: float) -> bool:
        waited = kernel32.WaitForSingleObject(handle, int(seconds * 1000))
        return waited == _WAIT_OBJECT_0

    try:
        yield exited_within
    finally:
        kernel32.TerminateProcess(handle, 1)  # no survivor after a failing run
        kernel32.CloseHandle(handle)


def _assert_only_the_systems_taskkill_ran(plant: _Plant, tree_died: bool) -> None:
    """The kill started the system's taskkill once, for the hook, and no stand-in."""
    fate = "died" if tree_died else "survived"
    assert not any(
        os.path.samefile(start.image, plant.path) for start in plant.started
    ), (
        "the stand-in planted in the current directory was started "
        f"(the hook's child {fate}): {plant.started}"
    )
    kills = [start for start in plant.started if start.is_taskkill]
    hooks = [start for start in plant.started if not start.is_taskkill]
    assert len(kills) == 1 and len(hooks) == 1, plant.started
    kill, hook = kills[0], hooks[0]
    assert os.path.samefile(kill.image, _system32() / "taskkill.exe"), kill
    assert kill.command_line.split()[-4:] == ["/F", "/T", "/PID", str(hook.pid)], kill
    # Nor does taskkill itself run inside the folder the app was started from.
    assert kill.current_directory is not None, kill
    assert os.path.samefile(kill.current_directory, _system32()), kill
    # It is told where Windows is by the kill, not by this process's environment.
    assert kill.environment is not None, kill
    roots = [v for n, v in kill.environment.items() if n.upper() == "SYSTEMROOT"]
    drives = [v for n, v in kill.environment.items() if n.upper() == "SYSTEMDRIVE"]
    assert len(roots) == 1 and os.path.samefile(roots[0], _system32().parent), roots
    assert [drive.upper() for drive in drives] == [_system32().drive.upper()], drives


@windows_only
def test_run_hooks_close_stops_the_windows_job_without_launching_taskkill(
    planted_taskkill, monkeypatch,
):
    """Closing the engine kills the job without searching for an executable.

    An engine without native custody is the only kind that launches a hook on
    Windows; the shipped Console attaches custody and refuses first.
    """
    from tldw_chatbook.Notes.git_process_containment import ProcessTreeController

    stopped = []
    stop = ProcessTreeController.stop_windows_hook

    async def observe_stop(controller, tree, *, deadline):
        result = await stop(controller, tree, deadline=deadline)
        stopped.append(result)
        return result

    monkeypatch.setattr(ProcessTreeController, "stop_windows_hook", observe_stop)
    pid_file = planted_taskkill.path.with_name("child.pid")
    spec = HookSpec(
        "PreToolUse", _hook_with_a_child(pid_file), timeout_s=_TREE_LIFETIME_S
    )
    config = RunHooksConfig(enabled=True, hooks=(spec,))
    engine = trusted_hook_engine(lambda: config, os.getcwd)
    with ThreadPoolExecutor(max_workers=1) as caller:
        try:
            firing = caller.submit(
                engine.fire, "PreToolUse", session_id="s", data={"tool_name": "t"}
            )
            with _watched(_child_pid(pid_file)) as child_exited_within:
                engine.close()  # the hook's worker sees this within 50 ms and kills
                outcome = firing.result(timeout=2 * _TREE_LIFETIME_S)
                tree_died = child_exited_within(10)
        finally:
            engine.close()
            for pool in (
                engine._notify_worker,
                engine._notification_pool,
                engine._pool,
            ):
                pool.shutdown(wait=True, cancel_futures=True)

    assert outcome.blocked, outcome
    assert stopped == [True]
    assert not any(start.is_taskkill for start in planted_taskkill.started)
    assert tree_died, "the hook's child outlived the kill of its process tree"


@windows_only
async def test_hooks_v2_kill_starts_the_systems_taskkill_not_one_in_the_current_directory(
    planted_taskkill,
):
    """``_terminate`` kills a launched hook's tree with the real program.

    ``_run`` refuses a Windows launch (R47) before a process exists, so no engine
    call reaches ``_terminate`` there. The test hands it what ``_run`` would have
    after a launch: the executor's own capture protocol on a real process.
    """
    pid_file = planted_taskkill.path.with_name("child.pid")
    executor = command_executor.CommandExecutor(HostProcessOwner())
    capture = command_executor._Capture()
    transport, _ = await asyncio.get_running_loop().subprocess_exec(
        lambda: capture,
        *_hook_with_a_child(pid_file),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    job = command_executor.CommandJob("planted-taskkill", ticket=None, capture=capture)
    try:
        child = await asyncio.to_thread(_child_pid, pid_file)
        with (
            pytest.MonkeyPatch.context() as patch,
            _watched(child) as child_exited_within,
        ):
            # After the kill, the Windows branch waits out its whole reap
            # allowance (it has no terminal proof to end the wait early).
            patch.setattr(command_executor, "REAP_SECONDS", 0.2)
            job.stop()  # as `_run` does immediately before `_terminate`
            terminal = await executor._terminate(job)
            tree_died = await asyncio.to_thread(child_exited_within, 10)
    finally:
        transport.close()

    assert terminal is False  # Windows never claims proof; custody stays retained
    _assert_only_the_systems_taskkill_ran(planted_taskkill, tree_died)
    assert tree_died, "the hook's child outlived the kill of its process tree"


@windows_only
def test_neither_the_program_nor_its_environment_follows_systemroot(planted_taskkill):
    """``SystemRoot`` and ``windir`` move neither the program nor what it is told."""
    from tldw_chatbook.Utils import windows_system_programs

    expected = _system32() / "taskkill.exe"  # read before the environment changes
    elsewhere = str(planted_taskkill.path.parent)
    python = getattr(sys, "_base_executable", None) or sys.executable
    victim = subprocess.Popen(
        [python, "-c", f"import time; time.sleep({_TREE_LIFETIME_S})"]
    )
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setenv("SystemRoot", elsewhere)
            patch.setenv("windir", elsewhere)
            resolved = windows_system_programs.system_program("taskkill.exe")
            windows_system_programs.taskkill_process_tree(victim.pid, timeout=30)
        try:
            victim.wait(10)
            died = True
        except subprocess.TimeoutExpired:
            died = False
    finally:
        victim.kill()
        victim.wait()

    assert ntpath.isabs(resolved)
    assert os.path.samefile(resolved, expected)
    _assert_only_the_systems_taskkill_ran(planted_taskkill, died)
    assert died, "the system's taskkill did not end the process it was given"


# ---------------------------------------------------------------------------
# Every system: the two sites against a simulated system directory.
# ---------------------------------------------------------------------------


class _NtOs:
    """``os`` as ``command_executor`` reads it, reporting Windows."""

    name = "nt"

    def __getattr__(self, attribute):
        return getattr(os, attribute)


class _LaunchedHook:
    """The transport surface ``_terminate`` touches, for a hook with this pid."""

    def __init__(self, pid: int) -> None:
        self._pid = pid

    def get_pid(self) -> int:
        return self._pid

    def get_pipe_transport(self, _fd: int) -> None:
        return None


def _kill_through(site: str, pid: int):
    """Run ``site``'s Windows kill branch for ``pid``; return what the site returned.

    The platform is patched for the call alone: each site chooses its branch
    from it, and nothing else may run under a false platform.
    """
    with pytest.MonkeyPatch.context() as patch:
        if site == "run_hooks":
            patch.setattr(sys, "platform", "win32")
            return run_hooks._kill_process_group(pid)
        patch.setattr(command_executor, "os", _NtOs())
        job = SimpleNamespace(
            capture=SimpleNamespace(transport=_LaunchedHook(pid)),
            cleanup_deadline=time.monotonic(),
        )
        executor = command_executor.CommandExecutor(HostProcessOwner())
        return asyncio.run(executor._terminate(job))


@pytest.fixture
def simulated_system_directory(tmp_path):
    """Stand in for the Win32 answer, and record every start instead of making it."""
    from tldw_chatbook.Utils import windows_system_programs

    directory = tmp_path / "System32"
    directory.mkdir()
    runs: list[tuple[list[str], dict]] = []

    def run(argv, **options):
        runs.append((list(argv), options))
        return subprocess.CompletedProcess(argv, 0)

    def direct_start(*arguments, **options):
        runs.append((["<Popen>", *map(str, arguments)], options))
        raise OSError("a process was started directly")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            windows_system_programs, "_system_directory", lambda: str(directory)
        )
        patch.setattr(subprocess, "run", run)
        patch.setattr(subprocess, "Popen", direct_start)
        yield SimpleNamespace(directory=directory, runs=runs)


@pytest.mark.parametrize("site", ["run_hooks", "hooks_v2"])
def test_kill_names_taskkill_by_its_path_in_the_system_directory(
    simulated_system_directory, site
):
    system = simulated_system_directory
    program = system.directory / "taskkill.exe"
    program.touch()

    with pytest.MonkeyPatch.context() as patch:
        # What this process believes about Windows must not reach taskkill.
        patch.setenv("SystemRoot", "elsewhere")
        patch.setenv("SYSTEMDRIVE", "Q:")
        returned = _kill_through(site, 4321)
        passed_through = os.environ["PATH"]

    assert returned in (None, False)  # neither site claims the tree is gone
    assert len(system.runs) == 1, system.runs
    argv, options = system.runs[0]
    assert argv == [str(program), "/F", "/T", "/PID", "4321"]
    assert os.path.isabs(argv[0])
    assert options["executable"] == str(program)
    assert options["cwd"] == str(system.directory)
    assert options["timeout"] == 1 and options["check"] is False
    environment = options["env"]
    assert {n: v for n, v in environment.items() if n.upper() == "SYSTEMROOT"} == {
        "SystemRoot": str(system.directory.parent)
    }
    assert {n: v for n, v in environment.items() if n.upper() == "SYSTEMDRIVE"} == {
        "SystemDrive": os.path.splitdrive(str(system.directory))[0]
    }
    assert environment["PATH"] == passed_through  # the rest is left alone


@pytest.mark.parametrize("site", ["run_hooks", "hooks_v2"])
def test_kill_starts_nothing_when_the_system_taskkill_is_missing(
    simulated_system_directory, site
):
    """No fallback to the bare name: a missing program is a failed kill, as before."""
    system = simulated_system_directory  # the directory holds no taskkill.exe

    returned = _kill_through(site, 4321)

    assert returned in (None, False)
    assert system.runs == []


@pytest.mark.parametrize(
    "name",
    [
        "",
        "taskkill",
        "taskkill.exe ",
        "taskkill.exe.",
        "..\\taskkill.exe",
        "../taskkill.exe",
        "sub\\taskkill.exe",
        "C:\\elsewhere\\taskkill.exe",
        "taskkill.exe:stream",
        "taskkill.cmd",
    ],
)
def test_system_program_accepts_only_a_plain_exe_file_name(
    simulated_system_directory, name
):
    from tldw_chatbook.Utils import windows_system_programs

    with pytest.raises(ValueError):
        windows_system_programs.system_program(name)


def test_system_program_refuses_a_system_directory_that_is_not_absolute(tmp_path):
    from tldw_chatbook.Utils import windows_system_programs

    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(tmp_path)
        Path("System32").mkdir()
        Path("System32", "taskkill.exe").touch()
        patch.setattr(windows_system_programs, "_system_directory", lambda: "System32")
        with pytest.raises(OSError):
            windows_system_programs.system_program("taskkill.exe")
