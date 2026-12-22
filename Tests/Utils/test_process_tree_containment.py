"""Cross-platform process-tree containment & Win32 Job Object parity tests (TASK-48307, ADR-427)."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest

from tldw_chatbook.Agents.workflow_phase import native_workflow_qualified
from tldw_chatbook.Skills_Interop import skill_script_runner
from tldw_chatbook.STT import executor_process_tree as stt_compat
from tldw_chatbook.Utils import platform_files
from tldw_chatbook.Utils import process_tree as pt


class _FakeWinJobApi:
    """In-memory mock of _WindowsJobApi recording exact call sequence & limits."""

    def __init__(self, *, fail_create: bool = False) -> None:
        self.fail_create = fail_create
        self.events: list[tuple[str, object]] = []
        self.next_handle = 100
        self.closed_handles: set[int] = set()
        self.terminated_handles: set[int] = set()
        self.assigned: list[tuple[int, int]] = []
        self.resumed_threads: list[int] = []
        self.last_limits: pt.JobResourceLimits | None = None

    def create_kill_on_close_job(
        self, limits: pt.JobResourceLimits | None = None
    ) -> int:
        if self.fail_create:
            raise OSError("Job Object unavailable in restricted container")
        self.last_limits = limits
        self.next_handle += 1
        h = self.next_handle
        self.events.append(("create", h))
        return h

    def assign_process(self, job_handle: int, pid: int) -> None:
        self.assigned.append((job_handle, pid))
        self.events.append(("assign", (job_handle, pid)))

    def resume_thread(self, thread_handle: int) -> None:
        self.resumed_threads.append(thread_handle)
        self.events.append(("resume", thread_handle))

    def terminate_job(self, job_handle: int) -> None:
        self.terminated_handles.add(job_handle)
        self.events.append(("terminate", job_handle))

    def wait_for_job_empty(self, job_handle: int, timeout: float) -> bool:
        self.events.append(("wait_empty", job_handle))
        return job_handle in self.terminated_handles

    def close_handle(self, job_handle: int) -> None:
        self.closed_handles.add(job_handle)
        self.events.append(("close", job_handle))


class _FakeWinPopen:
    def __init__(self, argv, **kwargs) -> None:
        self.argv = argv
        self.kwargs = kwargs
        self.pid = 4242
        self._thread_handle = 777
        self._returncode: int | None = None

    def poll(self) -> int | None:
        return self._returncode

    def terminate(self) -> None:
        self._returncode = 1

    def kill(self) -> None:
        self._returncode = 1

    def wait(self, timeout: float | None = None) -> int:
        self._returncode = 1 if self._returncode is None else self._returncode
        return self._returncode


def test_stt_compat_shim_reexports_canonical_utils_process_tree():
    assert stt_compat.ExecutorProcessTree is pt.ExecutorProcessTree
    assert stt_compat.ProcessContainmentError is pt.ProcessContainmentError
    assert stt_compat.WorkerContainmentIdentity is pt.WorkerContainmentIdentity
    assert stt_compat._WindowsJobApi is pt._WindowsJobApi


def test_windows_race_free_suspended_enrollment_limits_and_teardown():
    api = _FakeWinJobApi()
    limits = pt.JobResourceLimits(
        max_memory_bytes=256 * 1024 * 1024,
        max_cpu_seconds=15.0,
        max_active_processes=8,
    )
    contained = pt.spawn_contained_subprocess(
        ["python.exe", "-c", "pass"],
        resource_limits=limits,
        platform_name="nt",
        windows_api=api,
        popen_factory=_FakeWinPopen,
    )
    # Must launch CREATE_SUSPENDED, assign to Job Object BEFORE resuming thread!
    assert contained.process.kwargs["creationflags"] == pt._WindowsJobApi.CREATE_SUSPENDED
    assert api.last_limits == limits
    event_kinds = [e[0] for e in api.events]
    assert event_kinds == ["create", "assign", "resume"]
    assert api.resumed_threads == [777]

    # Teardown must terminate Job Object, prove ActiveProcesses == 0, and close handle:
    assert contained.terminate_and_prove_dead(term_timeout=0.2, kill_timeout=0.5) is True
    assert [e[0] for e in api.events] == [
        "create",
        "assign",
        "resume",
        "terminate",
        "wait_empty",
        "close",
    ]


def test_windows_job_object_probe_qualifies_workflows_and_skill_scripts(monkeypatch):
    ok_api = _FakeWinJobApi(fail_create=False)
    bad_api = _FakeWinJobApi(fail_create=True)

    assert pt.windows_job_object_available(platform_name="nt", windows_api=ok_api) is True
    assert pt.windows_job_object_available(platform_name="nt", windows_api=bad_api) is False
    assert pt.process_tree_containment_available(platform_name="nt", windows_api=ok_api) is True
    assert pt.process_tree_containment_available(platform_name="nt", windows_api=bad_api) is False

    # Simulate Windows host with working Job Objects -> workflow & skill runner qualified!
    monkeypatch.setattr(platform_files, "_os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(skill_script_runner, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(pt, "windows_job_object_available", lambda **_kw: True)
    assert platform_files.supports_native_process_groups() is True
    assert native_workflow_qualified() is True
    assert skill_script_runner.sandbox_supported() is True

    # Simulate Windows host where Job Object creation fails -> fails closed!
    monkeypatch.setattr(pt, "windows_job_object_available", lambda **_kw: False)
    assert platform_files.supports_native_process_groups() is False
    assert native_workflow_qualified() is False
    assert skill_script_runner.sandbox_supported() is False


@pytest.mark.skipif(os.name != "posix", reason="POSIX real-grandchild subprocess proof")
def test_posix_spawn_contained_subprocess_kills_grandchild_descendants(tmp_path: Path):
    pid_file = tmp_path / "grandchild.pid"
    script = (
        "import subprocess, sys, time; "
        f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
        f"open({str(pid_file)!r}, 'w').write(str(p.pid)); "
        "time.sleep(60)"
    )
    contained = pt.spawn_contained_subprocess([sys.executable, "-c", script], cwd=tmp_path)
    try:
        deadline = time.monotonic() + 5.0
        while not pid_file.exists() or not pid_file.read_text().strip():
            if time.monotonic() >= deadline:
                raise AssertionError("grandchild did not write pid file")
            time.sleep(0.05)
        grandchild_pid = int(pid_file.read_text().strip())
        # Verify grandchild is alive before teardown:
        os.kill(grandchild_pid, 0)

        # Terminate entire process tree and prove death:
        assert contained.terminate_and_prove_dead(term_timeout=0.3, kill_timeout=1.5) is True

        # Neither direct child nor grandchild may remain alive:
        with pytest.raises(ProcessLookupError):
            os.kill(grandchild_pid, 0)
    finally:
        contained.terminate_and_prove_dead(term_timeout=0.1, kill_timeout=0.5)


def test_windows_suspended_spawn_falls_back_to_resume_process_threads_when_thread_handle_missing():
    class _ApiWithToolhelp(_FakeWinJobApi):
        def __init__(self) -> None:
            super().__init__()
            self.resumed_pids: list[int] = []

        def resume_process_threads(self, pid: int) -> int:
            self.resumed_pids.append(pid)
            self.events.append(("resume_pid", pid))
            return 1

    class _NoThreadHandlePopen(_FakeWinPopen):
        def __init__(self, argv, **kwargs) -> None:
            super().__init__(argv, **kwargs)
            delattr(self, "_thread_handle")

    api = _ApiWithToolhelp()
    contained = pt.spawn_contained_subprocess(
        ["python.exe", "-c", "pass"],
        platform_name="nt",
        windows_api=api,
        popen_factory=_NoThreadHandlePopen,
    )
    assert api.resumed_pids == [4242]
    assert [e[0] for e in api.events] == ["create", "assign", "resume_pid"]
    assert contained.terminate_and_prove_dead(term_timeout=0.1, kill_timeout=0.2) is True
