---
id: TASK-46320
title: Measure whether an explicit runtime dispose before the harness view-worker drain causes SqliteRetirementIncomplete
status: To Do
assignee: []
created_date: '2026-12-12 10:16'
labels:
  - console
  - tests
  - flaky
  - follow-up
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
While proving `Tests/UI/test_console_fallback_pressed_draft.py` at `-n 4` on Windows, TASK-42240 (PR #4156) saw its explicit `await runtime.dispose()` raise `SqliteRetirementIncomplete: sqlite_retirement_incomplete:AgentRuns` after a passing test body in 3 of 24 runs. Removing that call fixed it, and nothing leaks: the test app is a `ConsoleHarness`, and the harness disposes the runtime itself after draining the Console view workers. On origin/dev 87e7233194 the chain is conftest's `retire_test_app_owners` (`Tests/conftest.py:527-556`), then `app_factory.drain_created_runtimes` (`Tests/UI/app_factory.py:287-292`), then `dispose_console_runtime` for each created app. `TldwCli._shutdown_console_runtime` does not run there. The explicit dispose ran before that view-worker drain.

19 Tests/UI files on dev call `await runtime.dispose()` explicitly (37 calls; 11 of them in `test_console_runtime_ownership.py`). #4156 removes one. If disposing before the view workers drain is what makes AgentRuns retirement incomplete, the others carry the same intermittent failure. Some of them may also exist to test dispose itself, and must keep it.

This is measurement first. Removing calls without evidence would trade a known flake for a possible leak. Related: TASK-42426, TASK-44744, TASK-45340 and TASK-45341 (AgentRuns retirement during Console disposal), and TASK-34661.

Source: local review of PR #4156 (TASK-42240), 2026-12-12.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 For a sample of these files, repeated loaded runs (at least as many as TASK-42240's 24) record how often the explicit dispose raises SqliteRetirementIncomplete, and with what still running
- [ ] #2 Whether dispose-before-drain is the cause is shown, for example by the rate with the drain moved first
- [ ] #3 Each file is classed as one of: tests dispose itself (keep), needs the drain first, or redundant with the harness teardown. The owner's decision on the change is recorded
- [ ] #4 Any changed file passes the same loaded runs with no retirement failure, and the harness still retires its runtime (no leak)
<!-- AC:END -->
