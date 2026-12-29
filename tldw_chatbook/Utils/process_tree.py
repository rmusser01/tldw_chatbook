"""Contain one local worker generation and all of its descendants (POSIX groups and Win32 Job Objects; TASK-48307, ADR-427)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import ctypes
from dataclasses import dataclass
import os
import signal
import subprocess
import threading
import time
from typing import Any


class ProcessContainmentError(RuntimeError):
    """Raised when a worker or subprocess cannot be safely admitted to containment."""


@dataclass(frozen=True, slots=True)
class JobResourceLimits:
    """Optional OS resource ceilings enforced on a Win32 Job Object."""

    max_memory_bytes: int | None = None
    max_cpu_seconds: float | None = None
    max_active_processes: int | None = None


@dataclass(frozen=True, slots=True)
class WorkerContainmentIdentity:
    """Worker-reported identity needed for parent-side containment."""

    pid: int
    process_group_id: int | None

    def __post_init__(self) -> None:
        if type(self.pid) is not int or self.pid <= 0:
            raise ValueError("pid must be a positive integer")
        if self.process_group_id is not None and (
            type(self.process_group_id) is not int or self.process_group_id <= 0
        ):
            raise ValueError("process_group_id must be a positive integer")


def enter_worker_containment() -> WorkerContainmentIdentity:
    """Enter the worker-side containment boundary before admission."""

    if os.name == "posix":
        os.setsid()
        return WorkerContainmentIdentity(
            pid=os.getpid(),
            process_group_id=os.getpgrp(),
        )
    return WorkerContainmentIdentity(pid=os.getpid(), process_group_id=None)


class _JobObjectBasicAccountingInformation(ctypes.Structure):
    _fields_ = [
        ("TotalUserTime", ctypes.c_longlong),
        ("TotalKernelTime", ctypes.c_longlong),
        ("ThisPeriodTotalUserTime", ctypes.c_longlong),
        ("ThisPeriodTotalKernelTime", ctypes.c_longlong),
        ("TotalPageFaultCount", ctypes.c_uint32),
        ("TotalProcesses", ctypes.c_uint32),
        ("ActiveProcesses", ctypes.c_uint32),
        ("TotalTerminatedProcesses", ctypes.c_uint32),
    ]


class _WindowsJobApi:
    """Lazy ctypes wrapper for Win32 Job Objects with KILL_ON_JOB_CLOSE and resource limits."""

    CREATE_SUSPENDED = 0x00000004
    KILL_ON_JOB_CLOSE = 0x00002000
    LIMIT_JOB_TIME = 0x00000004
    LIMIT_ACTIVE_PROCESS = 0x00000008
    LIMIT_JOB_MEMORY = 0x00000200
    _BASIC_ACCOUNTING_INFORMATION = 1
    _EXTENDED_LIMIT_INFORMATION = 9
    _EMPTY_POLL_SECONDS = 0.01
    _PROCESS_TERMINATE = 0x0001
    _PROCESS_SET_QUOTA = 0x0100
    _PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    _THREAD_SUSPEND_RESUME = 0x0002

    def __init__(self) -> None:
        if os.name != "nt":
            raise OSError("Windows Job Objects require Windows")
        from ctypes import wintypes

        self._ctypes: Any = ctypes
        self._wintypes: Any = wintypes
        self._kernel32: Any = self._ctypes.WinDLL("kernel32", use_last_error=True)

        class BasicLimitInformation(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_longlong),
                ("PerJobUserTimeLimit", ctypes.c_longlong),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class IoCounters(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_ulonglong),
                ("WriteOperationCount", ctypes.c_ulonglong),
                ("OtherOperationCount", ctypes.c_ulonglong),
                ("ReadTransferCount", ctypes.c_ulonglong),
                ("WriteTransferCount", ctypes.c_ulonglong),
                ("OtherTransferCount", ctypes.c_ulonglong),
            ]

        class ExtendedLimitInformation(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", BasicLimitInformation),
                ("IoInfo", IoCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        self._ExtendedLimitInformation = ExtendedLimitInformation
        kernel32 = self._kernel32
        kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.SetInformationJobObject.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            wintypes.LPVOID,
            wintypes.DWORD,
        ]
        kernel32.SetInformationJobObject.restype = wintypes.BOOL
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.AssignProcessToJobObject.argtypes = [
            wintypes.HANDLE,
            wintypes.HANDLE,
        ]
        kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        kernel32.TerminateJobObject.restype = wintypes.BOOL
        kernel32.QueryInformationJobObject.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            wintypes.LPVOID,
            wintypes.DWORD,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        kernel32.QueryInformationJobObject.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        if hasattr(kernel32, "ResumeThread"):
            kernel32.ResumeThread.argtypes = [wintypes.HANDLE]
            kernel32.ResumeThread.restype = wintypes.DWORD
        if hasattr(kernel32, "CreateToolhelp32Snapshot"):
            kernel32.CreateToolhelp32Snapshot.argtypes = [
                wintypes.DWORD,
                wintypes.DWORD,
            ]
            kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        if hasattr(kernel32, "Thread32First"):
            kernel32.Thread32First.argtypes = [wintypes.HANDLE, wintypes.LPVOID]
            kernel32.Thread32First.restype = wintypes.BOOL
        if hasattr(kernel32, "Thread32Next"):
            kernel32.Thread32Next.argtypes = [wintypes.HANDLE, wintypes.LPVOID]
            kernel32.Thread32Next.restype = wintypes.BOOL
        if hasattr(kernel32, "OpenThread"):
            kernel32.OpenThread.argtypes = [
                wintypes.DWORD,
                wintypes.BOOL,
                wintypes.DWORD,
            ]
            kernel32.OpenThread.restype = wintypes.HANDLE

    def _last_error(self, operation: str) -> OSError:
        error = self._ctypes.get_last_error()
        return OSError(error, f"{operation} failed")

    def _handle_value(self, handle: Any) -> int:
        return int(self._ctypes.cast(handle, self._ctypes.c_void_p).value or 0)

    def create_kill_on_close_job(
        self, limits: JobResourceLimits | None = None
    ) -> int:
        """Create one Job Object configured to kill members on close (+ optional limits)."""

        handle = self._handle_value(self._kernel32.CreateJobObjectW(None, None))
        if not handle:
            raise self._last_error("CreateJobObjectW")
        info = self._ExtendedLimitInformation()
        flags = self.KILL_ON_JOB_CLOSE
        if limits is not None:
            if limits.max_memory_bytes is not None and limits.max_memory_bytes > 0:
                flags |= self.LIMIT_JOB_MEMORY
                info.JobMemoryLimit = int(limits.max_memory_bytes)
            if limits.max_cpu_seconds is not None and limits.max_cpu_seconds > 0:
                flags |= self.LIMIT_JOB_TIME
                # Win32 PerJobUserTimeLimit is in 100-nanosecond ticks.
                info.BasicLimitInformation.PerJobUserTimeLimit = int(
                    float(limits.max_cpu_seconds) * 10_000_000
                )
            if (
                limits.max_active_processes is not None
                and limits.max_active_processes > 0
            ):
                flags |= self.LIMIT_ACTIVE_PROCESS
                info.BasicLimitInformation.ActiveProcessLimit = int(
                    limits.max_active_processes
                )
        info.BasicLimitInformation.LimitFlags = flags
        if not self._kernel32.SetInformationJobObject(
            handle,
            self._EXTENDED_LIMIT_INFORMATION,
            self._ctypes.byref(info),
            self._ctypes.sizeof(info),
        ):
            error = self._last_error("SetInformationJobObject")
            self.close_handle(handle)
            raise error
        return handle

    def assign_process(self, job_handle: int, pid: int) -> None:
        """Open and assign one already-spawned process to ``job_handle``."""

        access = (
            self._PROCESS_TERMINATE
            | self._PROCESS_SET_QUOTA
            | self._PROCESS_QUERY_LIMITED_INFORMATION
        )
        process_handle = self._handle_value(
            self._kernel32.OpenProcess(access, False, pid)
        )
        if not process_handle:
            raise self._last_error("OpenProcess")
        try:
            if not self._kernel32.AssignProcessToJobObject(job_handle, process_handle):
                raise self._last_error("AssignProcessToJobObject")
        finally:
            self._kernel32.CloseHandle(process_handle)

    def resume_thread(self, thread_handle: int) -> None:
        """Resume a process's primary thread after race-free Job Object assignment."""
        if not thread_handle:
            return
        res = int(self._kernel32.ResumeThread(thread_handle))
        if res == 0xFFFFFFFF:
            raise self._last_error("ResumeThread")

    def resume_process_threads(self, pid: int) -> int:
        """Enumerate and resume suspended threads belonging to ``pid`` via Toolhelp32."""
        import ctypes as _ct
        from ctypes import wintypes

        TH32CS_SNAPTHREAD = 0x00000004
        THREAD_SUSPEND_RESUME = 0x0002
        INVALID_HANDLE_VALUE = _ct.c_void_p(-1).value

        class THREADENTRY32(_ct.Structure):
            _fields_ = [
                ("dwSize", wintypes.DWORD),
                ("cntUsage", wintypes.DWORD),
                ("th32ThreadID", wintypes.DWORD),
                ("th32OwnerProcessID", wintypes.DWORD),
                ("tpBasePri", wintypes.LONG),
                ("tpDeltaPri", wintypes.LONG),
                ("dwFlags", wintypes.DWORD),
            ]

        snap = self._handle_value(
            self._kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0)
        )
        if not snap or snap == INVALID_HANDLE_VALUE:
            raise self._last_error("CreateToolhelp32Snapshot")
        resumed = 0
        try:
            entry = THREADENTRY32()
            entry.dwSize = _ct.sizeof(THREADENTRY32)
            ok = bool(self._kernel32.Thread32First(snap, _ct.byref(entry)))
            while ok:
                if int(entry.th32OwnerProcessID) == int(pid):
                    t_handle = self._handle_value(
                        self._kernel32.OpenThread(
                            THREAD_SUSPEND_RESUME, False, int(entry.th32ThreadID)
                        )
                    )
                    if t_handle:
                        try:
                            self.resume_thread(t_handle)
                            resumed += 1
                        finally:
                            self._kernel32.CloseHandle(t_handle)
                ok = bool(self._kernel32.Thread32Next(snap, _ct.byref(entry)))
        finally:
            self._kernel32.CloseHandle(snap)
        return resumed

    def terminate_job(self, job_handle: int) -> None:
        """Terminate every process currently assigned to the job."""

        if not self._kernel32.TerminateJobObject(job_handle, 1):
            raise self._last_error("TerminateJobObject")

    def wait_for_job_empty(self, job_handle: int, timeout: float) -> bool:
        """Wait until every process assigned to one job has exited."""

        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            accounting = _JobObjectBasicAccountingInformation()
            if not self._kernel32.QueryInformationJobObject(
                job_handle,
                self._BASIC_ACCOUNTING_INFORMATION,
                self._ctypes.byref(accounting),
                self._ctypes.sizeof(accounting),
                None,
            ):
                raise self._last_error("QueryInformationJobObject")
            if accounting.ActiveProcesses == 0:
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            time.sleep(min(self._EMPTY_POLL_SECONDS, remaining))

    def close_handle(self, job_handle: int) -> None:
        """Close a Job Object handle if present."""

        if job_handle and not self._kernel32.CloseHandle(job_handle):
            raise self._last_error("CloseHandle")


class ExecutorProcessTree:
    """Parent-owned containment lifecycle for one worker generation."""

    def __init__(
        self,
        process: Any,
        admission_event: Any,
        identity: WorkerContainmentIdentity,
        *,
        platform_name: str | None = None,
        windows_api: Any | None = None,
        resource_limits: JobResourceLimits | None = None,
    ) -> None:
        if type(identity) is not WorkerContainmentIdentity:
            raise TypeError("identity must be a WorkerContainmentIdentity")
        if getattr(process, "pid", None) != identity.pid:
            raise ValueError("worker identity does not match process")
        self._process = process
        self._admission_event = admission_event
        self._identity = identity
        self._platform_name = platform_name or os.name
        if self._platform_name not in {"posix", "nt"}:
            raise ValueError("unsupported process containment platform")
        self._windows_api = windows_api
        self._resource_limits = resource_limits
        self._lock = threading.RLock()
        self._job_handle = 0
        self._admitted = False
        self._quarantined = False
        self._closed = False

    @property
    def admitted(self) -> bool:
        """Return whether this generation passed parent admission."""

        with self._lock:
            return self._admitted

    @property
    def quarantined(self) -> bool:
        """Return whether worker-tree death could not be proven."""

        with self._lock:
            return self._quarantined

    def admit(self) -> None:
        """Establish platform containment before releasing the worker."""

        with self._lock:
            self._admit_locked()

    def _admit_locked(self) -> None:
        if self._closed or self._quarantined:
            raise ProcessContainmentError("worker containment is unavailable")
        if self._admitted:
            return
        if not self._process.is_alive():
            raise ProcessContainmentError("worker exited before containment admission")
        try:
            if self._platform_name == "nt":
                api = self._windows_api or _WindowsJobApi()
                self._windows_api = api
                if self._resource_limits is not None:
                    self._job_handle = api.create_kill_on_close_job(
                        self._resource_limits
                    )
                else:
                    self._job_handle = api.create_kill_on_close_job()
                api.assign_process(self._job_handle, self._identity.pid)
            elif self._identity.process_group_id != self._identity.pid:
                raise ProcessContainmentError(
                    "POSIX worker did not establish its own process group"
                )
            self._admission_event.set()
            self._admitted = True
        except BaseException as error:
            self._admitted = False
            self._terminate_unadmitted()
            self._close_job_handle()
            self._quarantined = self._process.is_alive()
            if isinstance(error, ProcessContainmentError):
                raise
            raise ProcessContainmentError(
                "worker process-tree admission failed"
            ) from error

    def terminate_tree(
        self,
        *,
        term_timeout: float = 2.0,
        kill_timeout: float = 2.0,
    ) -> bool:
        """Terminate the contained tree and return only after proven death."""

        with self._lock:
            if self._closed:
                if self._job_handle:
                    try:
                        self._close_job_handle()
                    except OSError:
                        self._quarantined = True
                return not self._quarantined
            self._admitted = False
            self._closed = True
            try:
                return self._terminate_tree_locked(
                    term_timeout=term_timeout,
                    kill_timeout=kill_timeout,
                )
            except BaseException:
                self._quarantined = True
                raise

    def _terminate_tree_locked(
        self,
        *,
        term_timeout: float,
        kill_timeout: float,
    ) -> bool:
        if self._platform_name == "posix":
            return self._terminate_posix_group(
                term_timeout=term_timeout,
                kill_timeout=kill_timeout,
            )

        job_proven_dead = not self._job_handle
        if self._job_handle and self._windows_api is not None:
            try:
                self._windows_api.terminate_job(self._job_handle)
                job_proven_dead = self._windows_api.wait_for_job_empty(
                    self._job_handle,
                    max(0.0, term_timeout),
                )
            except OSError:
                job_proven_dead = False
        if self._process.is_alive() and not self._job_handle:
            self._process.terminate()
        self._process.join(max(0.0, term_timeout))

        if self._process.is_alive() or not job_proven_dead:
            if self._job_handle and self._windows_api is not None:
                try:
                    self._windows_api.terminate_job(self._job_handle)
                    job_proven_dead = self._windows_api.wait_for_job_empty(
                        self._job_handle,
                        max(0.0, kill_timeout),
                    )
                except OSError:
                    job_proven_dead = False
            elif self._process.is_alive():
                try:
                    self._process.kill()
                except OSError:
                    pass
            self._process.join(max(0.0, kill_timeout))

        cleanup_proven = not self._process.is_alive() and job_proven_dead
        if not cleanup_proven:
            self._quarantined = True
        try:
            self._close_job_handle()
        except OSError:
            self._quarantined = True
            return False
        return cleanup_proven

    def _terminate_posix_group(
        self,
        *,
        term_timeout: float,
        kill_timeout: float,
    ) -> bool:
        """Signal and prove death of the group independently of its leader."""

        group_id = self._identity.process_group_id
        if group_id is None:
            self._quarantined = True
            return False
        if self._posix_group_exists(group_id):
            try:
                os.killpg(group_id, signal.SIGTERM)
            except ProcessLookupError:
                pass
        self._process.join(max(0.0, term_timeout))
        group_dead = self._wait_for_posix_group_exit(group_id, term_timeout)
        if self._process.is_alive() or not group_dead:
            try:
                os.killpg(group_id, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self._process.join(max(0.0, kill_timeout))
            group_dead = self._wait_for_posix_group_exit(group_id, kill_timeout)
        if self._process.is_alive() or not group_dead:
            self._quarantined = True
            return False
        self._closed = True
        return True

    @staticmethod
    def _posix_group_exists(group_id: int) -> bool:
        try:
            os.killpg(group_id, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    @classmethod
    def _wait_for_posix_group_exit(cls, group_id: int, timeout: float) -> bool:
        deadline = time.monotonic() + max(0.0, timeout)
        while cls._posix_group_exists(group_id) and time.monotonic() < deadline:
            time.sleep(0.01)
        return not cls._posix_group_exists(group_id)

    def close(self) -> bool:
        """Idempotently close containment, terminating a live worker if needed."""

        with self._lock:
            if self._closed:
                if self._job_handle:
                    try:
                        self._close_job_handle()
                    except OSError:
                        self._quarantined = True
                return not self._quarantined
            return self.terminate_tree()

    def _terminate_unadmitted(self) -> None:
        if not self._process.is_alive():
            return
        self._process.terminate()
        self._process.join(2.0)
        if self._process.is_alive():
            self._process.kill()
            self._process.join(2.0)

    def _close_job_handle(self) -> None:
        with self._lock:
            if not self._job_handle:
                return
            job_handle = self._job_handle
            if self._windows_api is not None:
                self._windows_api.close_handle(job_handle)
            self._job_handle = 0


_WINDOWS_JOB_PROBE_LOCK = threading.Lock()
_WINDOWS_JOB_PROBE_CACHE: bool | None = None


def windows_job_object_available(
    *,
    platform_name: str | None = None,
    windows_api: Any | None = None,
) -> bool:
    """Probe whether Win32 Job Object containment is available on this host."""
    plat = os.name if platform_name is None else platform_name
    if plat != "nt":
        return False
    if windows_api is None and platform_name is None:
        with _WINDOWS_JOB_PROBE_LOCK:
            global _WINDOWS_JOB_PROBE_CACHE
            if _WINDOWS_JOB_PROBE_CACHE is not None:
                return _WINDOWS_JOB_PROBE_CACHE
    try:
        api = windows_api or _WindowsJobApi()
        handle = api.create_kill_on_close_job()
        api.close_handle(handle)
        ok = True
    except Exception:
        ok = False
    if windows_api is None and platform_name is None:
        with _WINDOWS_JOB_PROBE_LOCK:
            _WINDOWS_JOB_PROBE_CACHE = ok
    return ok


def process_tree_containment_available(
    *,
    platform_name: str | None = None,
    windows_api: Any | None = None,
) -> bool:
    """Return True if whole-tree process containment & death proof are supported."""
    plat = os.name if platform_name is None else platform_name
    if plat == "posix":
        return hasattr(os, "killpg")
    if plat == "nt":
        return windows_job_object_available(
            platform_name=plat, windows_api=windows_api
        )
    return False


class _PopenAdapter:
    def __init__(self, proc: Any) -> None:
        self._proc = proc
        self.pid = int(proc.pid)

    def is_alive(self) -> bool:
        return self._proc.poll() is None

    def terminate(self) -> None:
        self._proc.terminate()

    def kill(self) -> None:
        self._proc.kill()

    def join(self, timeout: float | None = None) -> None:
        try:
            self._proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            pass


class ContainedSubprocess:
    """One subprocess paired with its OS-enforced process-tree containment boundary."""

    def __init__(
        self,
        process: Any,
        tree: ExecutorProcessTree,
    ) -> None:
        self.process = process
        self.tree = tree

    @property
    def pid(self) -> int:
        return int(self.process.pid)

    def terminate_and_prove_dead(
        self,
        *,
        term_timeout: float = 0.5,
        kill_timeout: float = 2.0,
    ) -> bool:
        """Terminate the entire process tree and return True only when death is proven."""
        return self.tree.terminate_tree(
            term_timeout=term_timeout,
            kill_timeout=kill_timeout,
        )


def spawn_contained_subprocess(
    argv: Sequence[str],
    *,
    cwd: str | os.PathLike[str] | None = None,
    env: Mapping[str, str] | None = None,
    stdin: Any = subprocess.DEVNULL,
    stdout: Any = subprocess.PIPE,
    stderr: Any = subprocess.PIPE,
    resource_limits: JobResourceLimits | None = None,
    platform_name: str | None = None,
    windows_api: Any | None = None,
    popen_factory: Any = subprocess.Popen,
) -> ContainedSubprocess:
    """Spawn a subprocess inside an OS process group (POSIX) or Job Object (Windows).

    On Windows, uses ``CREATE_SUSPENDED`` -> ``AssignProcessToJobObject`` ->
    ``ResumeThread`` when the spawned process exposes its main thread handle so
    no grandchild can escape before job assignment.
    """
    plat = os.name if platform_name is None else platform_name
    popen_kwargs: dict[str, Any] = {
        "cwd": str(cwd) if cwd is not None else None,
        "env": dict(env) if env is not None else None,
        "stdin": stdin,
        "stdout": stdout,
        "stderr": stderr,
        "shell": False,
    }
    suspended = False
    if plat == "posix":
        popen_kwargs["start_new_session"] = True
    elif plat == "nt":
        popen_kwargs["creationflags"] = _WindowsJobApi.CREATE_SUSPENDED
        suspended = True

    proc = popen_factory(list(argv), **popen_kwargs)
    identity = WorkerContainmentIdentity(
        pid=int(proc.pid),
        process_group_id=int(proc.pid) if plat == "posix" else None,
    )
    tree = ExecutorProcessTree(
        _PopenAdapter(proc),
        threading.Event(),
        identity,
        platform_name=plat,
        windows_api=windows_api,
        resource_limits=resource_limits,
    )
    try:
        if proc.poll() is None:
            tree.admit()
        if suspended and plat == "nt":
            api = tree._windows_api or windows_api
            if api is None:
                raise ProcessContainmentError(
                    "Windows Job Object API unavailable to resume suspended child"
                )
            thread_handle = getattr(proc, "_thread_handle", None)
            if thread_handle:
                api.resume_thread(int(thread_handle))
            elif hasattr(api, "resume_process_threads"):
                resumed = int(api.resume_process_threads(int(proc.pid)))
                if resumed <= 0 and proc.poll() is None:
                    raise ProcessContainmentError(
                        f"Failed to resume suspended Windows child threads for pid={proc.pid}"
                    )
            else:
                raise ProcessContainmentError(
                    "Windows Job API cannot resume suspended child process threads"
                )
    except BaseException:
        tree.terminate_tree(term_timeout=0.2, kill_timeout=1.0)
        raise
    return ContainedSubprocess(proc, tree)


__all__ = [
    "ContainedSubprocess",
    "ExecutorProcessTree",
    "JobResourceLimits",
    "ProcessContainmentError",
    "WorkerContainmentIdentity",
    "_JobObjectBasicAccountingInformation",
    "_WindowsJobApi",
    "enter_worker_containment",
    "process_tree_containment_available",
    "spawn_contained_subprocess",
    "windows_job_object_available",
]
