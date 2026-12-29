# Design Spec: Cross-Platform Win32 Job Object Process-Tree Containment Parity (`TASK-48307`)

- **Date:** 2026-12-21
- **Task:** `TASK-48307`
- **ADR:** `backlog/decisions/427-windows-process-tree-containment-parity.md` (amends ADR-163, ADR-285)
- **ADR required:** yes (`backlog/decisions/427-windows-process-tree-containment-parity.md`)

## Architecture

1. **`tldw_chatbook/Utils/process_tree.py`** (kernel layer, stdlib-only):
   - Canonical home of `ExecutorProcessTree`, `WorkerContainmentIdentity`, `ProcessContainmentError`, `enter_worker_containment`, and `_WindowsJobApi` (with `tldw_chatbook/STT/executor_process_tree.py` retained as a full backward-compatible re-export shim).
   - Extends `_WindowsJobApi` with `JobResourceLimits` (`max_memory_bytes`, `max_cpu_seconds`, `max_active_processes`), `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_JOB_MEMORY | JOB_OBJECT_LIMIT_JOB_TIME | JOB_OBJECT_LIMIT_ACTIVE_PROCESS`, and `CREATE_SUSPENDED` → `AssignProcessToJobObject` → `ResumeThread` race-free enrollment.
   - Adds `windows_job_object_available()`, `process_tree_containment_available()`, `ContainedSubprocess`, and `spawn_contained_subprocess(...)` providing unified whole-tree launch, termination, and death-proof across macOS, Linux, and Windows.
2. **Platform qualification & wiring:**
   - `Utils/platform_files.py::supports_native_process_groups()` returns `True` on POSIX (`os.killpg`) OR on Windows when `windows_job_object_available()` succeeds, qualifying `Agents/workflow_phase.py::native_workflow_qualified()` and `Agents/run_hooks.py::native_hook_launch_supported()` on Windows while failing closed if Job Objects are unavailable.
   - `Agents/hooks_v2/command_executor.py` gates Windows launches on `windows_job_object_available()` instead of unconditionally returning `unsupported_platform`, enrolling Windows hook children in a `KILL_ON_JOB_CLOSE` Job Object and proving termination via `TerminateJobObject` + `ActiveProcesses == 0`.
   - `Agents/run_hooks.py` enrolls Windows hook children in a `KILL_ON_JOB_CLOSE` Job Object and proves whole-tree death on timeout/cancel/cleanup.
   - `Skills_Interop/skill_script_runner.py` enables Windows execution when `windows_job_object_available()` succeeds, running `target_argv` under `spawn_contained_subprocess` with `JobResourceLimits(max_memory_bytes, max_cpu_seconds)`, scrubbed Windows environment, bounded stream readers, and verified whole-tree teardown.
