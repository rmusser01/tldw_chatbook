# ADR-427: Windows Process-Tree Containment Parity for Hooks, Workflows, and Skill Scripts

Status: Proposed 2026-12-21
Date: 2026-12-21
Amends: [ADR-163](163-expanded-console-hook-runtime.md), [ADR-285](285-console-runtime-native-resource-ownership.md)
Related Tasks: [TASK-48307](../tasks/task-48307%20-%20Wire-Win32-Job-Object-containment-into-hooks-workflows-and-skill-scripts.md), [TASK-48308](../tasks/task-48308%20-%20Add-hosted-Windows-Linux-and-macOS-qualification-gates-for-harness-subsystems.md)
Related ADRs: [ADR-094](094-raw-and-virtual-cli-execution-boundaries.md), [ADR-163](163-expanded-console-hook-runtime.md), [ADR-285](285-console-runtime-native-resource-ownership.md)

## Context

On `origin/dev`, four core agent-harness subsystems fail closed or refuse execution on Windows (`sys.platform == "win32"`):

1. `Agents/run_hooks.py` (`UNSUPPORTED_PLATFORM`: legacy attached hooks fail closed on Windows; enabled `PreToolUse` hooks block matching tool calls).
2. `Agents/hooks_v2/command_executor.py` (line 229: returns `failure = "unsupported_platform"` before launch on `win32`).
3. `Agents/workflow_phase.py` (`native_workflow_qualified()` delegates to `supports_native_process_groups()`, refusing native phased workflows on Windows).
4. `Skills_Interop/skill_script_runner.py` (`_SANDBOX_UNSUPPORTED_MESSAGE`: explicitly POSIX-only, relying on `start_new_session=True` + `resource.setrlimit`).

Yet `tldw_chatbook/STT/executor_process_tree.py` (`ExecutorProcessTree`) **already implements** full Win32 Job Object containment (`CreateJobObjectW`, `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`, `AssignProcessToJobObject`, `TerminateJobObject`, `QueryInformationJobObject`) and proves whole-tree termination on Windows for `raw_cli_executor.py`.

Supporting Windows alongside Linux and macOS is a hard P0 requirement for the 200-developer rollout.

## Decision

1. **Promote `ExecutorProcessTree` to a shared cross-platform process-tree containment primitive:**
   - Extract (or re-export via a kernel-layer module such as `Utils/process_tree.py` with a compatibility shim in `STT/executor_process_tree.py`) one shared process-tree owner supporting POSIX process groups (`start_new_session=True` + `killpg` + liveness verification) on macOS/Linux and **Win32 Job Objects** (`CreateJobObjectW`, `KILL_ON_JOB_CLOSE`, `CREATE_SUSPENDED` → `AssignProcessToJobObject` → `ResumeThread` race-free enrollment, `TerminateJobObject`, and `QueryInformationJobObject` `ActiveProcesses == 0` proof) on Windows.
   - Add optional Win32 Job Object resource limits (`JOB_OBJECT_LIMIT_PROCESS_MEMORY`, `JOB_OBJECT_LIMIT_JOB_TIME`, `JOB_OBJECT_LIMIT_ACTIVE_PROCESS`) to mirror POSIX `setrlimit` bounds for skill scripts.

2. **Wire Windows Job Object custody into all four blocked subsystems:**
   - **`Agents/run_hooks.py`** and **`Agents/hooks_v2/command_executor.py`:** Remove the unconditional `win32` `unsupported_platform` short-circuit when Win32 Job Object creation succeeds; retain fail-closed refusal only if Job Object creation/assignment itself fails (e.g., nested non-breakable job on restricted legacy Windows).
   - **`Agents/workflow_phase.py`:** Update `native_workflow_qualified()` to check `supports_native_process_tree_containment()` (True on POSIX with process groups AND on Windows when a probe Job Object with `KILL_ON_JOB_CLOSE` + `ActiveProcesses` query succeeds).
   - **`Skills_Interop/skill_script_runner.py`:** Implement the Windows runner path using Job Object memory/CPU/process limits, bounded stdout/stderr reader threads, scrubbed environment, and `TerminateJobObject` + `ActiveProcesses == 0` teardown proof.

3. **Hosted 3-OS CI qualification:**
   - Extend GitHub Actions qualification (`.github/workflows/tool-recovery.yml` or a dedicated cross-OS harness matrix) to execute real subprocess hook, hook v2, skill-script, raw-shell, and native-workflow containment tests on **Ubuntu Linux, macOS, and Windows Server** with zero `win32` skips for the promoted capabilities.

## Consequences

- Developers on Windows, macOS, and Linux get identical hook enforcement, skill script execution, and phased workflow support.
- `CREATE_SUSPENDED` enrollment eliminates the spawn-to-assign race window where a Windows child could spawn an escaped grandchild before Job assignment.
- If a host environment genuinely prevents Job Object containment, every subsystem still fails closed with an explicit diagnostic rather than leaking orphaned processes.

## Alternatives Considered

- **Requiring WSL2 for Windows developers:** Rejected because native Windows Terminal + PowerShell/cmd developers expect first-class native Chatbook execution without mandatory Linux VM overhead for hooks and workflows.
- **Using `taskkill /F /T` alone without Job Objects:** Rejected because `taskkill` cannot prevent spawn races or prove zero active descendants once an intermediate parent exits (`ActiveProcesses == 0` on a Job Object provides kernel-level proof).
