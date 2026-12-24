---
id: TASK-48307
title: 'Wire Win32 Job Object containment into hooks, workflows, and skill scripts'
status: To Do
assignee: []
created_date: '2026-12-21 12:10'
labels:
  - harness-200dev
  - gate-2
  - windows
  - security
dependencies: []
references:
  - backlog/decisions/427-windows-process-tree-containment-parity.md
  - tldw_chatbook/STT/executor_process_tree.py
  - tldw_chatbook/Agents/run_hooks.py
  - tldw_chatbook/Agents/hooks_v2/command_executor.py
  - tldw_chatbook/Agents/workflow_phase.py
  - tldw_chatbook/Skills_Interop/skill_script_runner.py
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Promote the existing Win32 Job Object controller in `STT/executor_process_tree.py` into a shared cross-platform process-tree containment primitive and wire it into `run_hooks.py`, `hooks_v2/command_executor.py`, `workflow_phase.py`, and `skill_script_runner.py` so Windows developers have full parity with macOS and Linux.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Shared cross-platform process-tree containment (`Utils/process_tree.py`, keeping a compat shim in `STT/executor_process_tree.py`) supports race-free `CREATE_SUSPENDED` -> `AssignProcessToJobObject` -> `ResumeThread` enrollment, `KILL_ON_JOB_CLOSE`, optional memory/CPU/active-process limits, `TerminateJobObject`, and `ActiveProcesses == 0` teardown proof on Windows.
- [ ] #2 Legacy `Agents/run_hooks.py` and v2 `Agents/hooks_v2/command_executor.py` execute real command hooks on Windows under Job Object containment instead of unconditionally refusing `win32` with `unsupported_platform`, failing closed only when Job Object containment itself is unavailable.
- [ ] #3 `Agents/workflow_phase.py::native_workflow_qualified()` returns `True` on Windows when Job Object containment probe succeeds, enabling native phased Console workflows on Windows.
- [ ] #4 `Skills_Interop/skill_script_runner.py` executes trusted skill scripts on Windows with bounded output readers, scrubbed environment, Job Object memory/CPU/process limits, and verified whole-tree teardown.
- [ ] #5 Real subprocess tests (including grandchild-spawning timeout/cancel tests) verify zero leaked descendants on Windows, Linux, and macOS.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/427-windows-process-tree-containment-parity.md
Reason: Amends ADR-163 and ADR-285 to establish Win32 Job Object containment qualification across hooks, workflows, and skill scripts.
<!-- SECTION:PLAN:END -->
