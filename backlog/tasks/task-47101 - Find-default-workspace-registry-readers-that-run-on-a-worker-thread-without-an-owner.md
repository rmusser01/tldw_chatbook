---
id: TASK-47101
title: Find default-workspace-registry readers that run on a worker thread without an owner
status: To Do
assignee: []
created_date: '2026-12-13 22:47'
labels:
  - workspaces
  - backup-recovery
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in TASK-46524's review. Most registry call sites (the review counted 46 of 50) read through a `LocalWorkspaceRegistryService` without entering `operation_owned_connection`. They rely on their caller to own the thread's handles: `worker_guard`, `run_finite_local_worker`, the main thread's cache (which a pause retires), or a held handle on Windows.

Confirmed from code: the five `_registry_factory()` readers in `Tools/workspace_file_roots.py` read the registry with no owned scope:
- `workspace_context_note`
- `frozen_workspace_roots`
- `folder_binding_roots`
- `allowed_file_roots`
- `current_folder_binding_exclusions`

Any of them reached from a worker thread with no such owner leaves that thread's handle open, and a backup's local pause then waits 30 s and refuses, as in TASK-46524. TASK-46524 fixed only the factory's construction handle. Whether any caller actually reaches these readers unowned has not been checked.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A census lists each registry reader that can run off the main thread, and the owner of its thread's handles
- [ ] #2 Each reader with no owner gets one at that reader (an owned scope or a finite-worker wrapper) with a test that fails before the change, or the notes record why it cannot run unowned
- [ ] #3 A guard (a lease-guard test or an architecture census) fails when a new reader runs unowned on a worker thread
<!-- AC:END -->
