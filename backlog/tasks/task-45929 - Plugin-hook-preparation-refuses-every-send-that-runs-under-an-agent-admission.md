---
id: TASK-45929
title: Plugin hook preparation refuses every send that runs under an agent admission
status: To Do
assignee: []
created_date: '2026-12-11 21:40'
labels:
  - bug
  - follow-up
  - architecture-review-2026-10-25
  - plugins
dependencies: []
priority: high
references:
  - tldw_chatbook/Chat/console_plugin_hook_preparation.py
  - tldw_chatbook/Backup_Recovery/admission_guard.py
  - Tests/Plugins/test_native_components.py
  - Tests/Plugins/test_declared_variables.py
---

## Description

Found by TASK-45926 (dev 4d58c6e4b7, 2026-12-11). `console_plugin_hook_preparation._Preparation` captures `captured_sources(None)` on the issuing task, which holds the agent turn's admission. It then runs `check()` in an `asyncio.to_thread` worker. In the worker, `RecoveryAdmissionGuard.captured_sources` sees a different `execution_identity()` and observes the sources afresh, with no service. The fresh set lacks three sources:
- the bridge's agent-runs database;
- `db.chachanotes.primary`;
- the run-log root.

So `check()` raises `RuntimeError("Plugin hook activation source changed.")`, and the send is refused with "Required hook initialization failed."

It was reproduced through the real `submit_draft` and `ConsoleRuntime`, with a probe that printed both source sets. It has not yet been reproduced in the running app. This is the same class of defect TASK-33620.1.18.1 fixed for `_EventSource.check()`.

Two nodes stay red until this is fixed:
- `Tests/Plugins/test_declared_variables.py::test_bridge_validates_captured_requirements_without_availability_rows`;
- `Tests/Plugins/test_native_components.py::test_actual_console_dependency_failure_blocks_owned_skill_only`.

## Acceptance Criteria
- [ ] Whether the defect reaches a user is established: a send in the running app (or a mounted-app test) with an owned plugin hook and an agent turn is either refused today or shown not to be
- [ ] A send that runs under an agent admission with an owned plugin hook is no longer refused for a source change that did not happen, and a real source change is still refused
- [ ] A test fails on dev and passes with the fix, with a negative control
- [ ] The two Tests/Plugins nodes above pass
