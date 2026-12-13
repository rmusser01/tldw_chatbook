---
id: TASK-46523
title: Mounted Console tests on an in-memory ChaChaNotes DB fail every worker-thread DB call
status: To Do
assignee: []
created_date: '2026-12-13 18:35'
labels:
  - testing
  - console
  - flaky-test
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-46192 traced a CI teardown flake. `Tests/UI/test_console_prompt_queue.py::test_shelf_pause_after_shelf_resume_lets_the_queued_turn_finish` failed with `sqlite3.OperationalError: no such table: console_trace_maintenance_state`, followed by "Native app workers remain uncertain; config retirement refused".

The test used `CharactersRAGDB(":memory:")`, and every thread's connection to `:memory:` is its own empty database. Legacy trace maintenance runs on worker threads, so every pass failed. Disposal then raised the error of any pass still in flight: `_dispose_owned` calls `maintenance_task.result()`, and `maintenance_error_must_propagate` is true once disposed. Teardown therefore failed only when a slow pass straddled it.

TASK-46192 fixed that one test by moving it to a file-backed DB. `attach_chachanotes_db(app)` still defaults to `:memory:` at 120 of the 126 calls in Tests/UI (AST count, 2026-12-13). Any mounted-Console test that outlives maintenance start (5 s after ui-ready) carries the same teardown race under load, and with it a red that blocks unrelated PRs.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each mounted-Console test that can reach a worker-thread DB call uses a file-backed ChaChaNotes DB (with console.agent_runtime off where it holds turns in its own gateway), or is shown never to reach one
- [ ] #2 A guard fails a mounted Console runtime test that runs on an in-memory DB past maintenance start, with a negative control
<!-- AC:END -->
