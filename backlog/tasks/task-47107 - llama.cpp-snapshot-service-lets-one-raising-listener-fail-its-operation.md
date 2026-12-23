---
id: TASK-47107
title: llama.cpp snapshot service lets one raising listener fail its operation
status: Done
assignee:
  - '@claude'
created_date: '2026-12-14 03:16'
updated_date: '2026-12-17 10:48'
labels:
  - llm-management
  - bug
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`LlamaCppSnapshotService._notify` (`LLM_Management/snapshot_service.py:537-540`) calls its listeners in a plain loop. One raising listener stops the others and propagates into the service's own task. TASK-45983's review traced two effects by reading the code:
- Inside `_operate`, a raise from `_phase` is caught by `except Exception` (:399-401). The operation is then marked `operation_failed`, or `outcome_unknown` once submitted, although the snapshot save itself may have succeeded. Before TASK-45983, leaving the Models screen mid-save made the snapshot manager raise `NoMatches` there.
- From `_initialize`, the exception lands in `_llamacpp_snapshot_setup_task`, which app shutdown awaits (`app_lifecycle.py:786-788`).

A UI listener's failure should not change the recorded outcome of a server-side operation.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A test with a raising listener shows the operation's recorded outcome is unchanged and the other listeners still run, and fails before the fix
- [x] #2 A listener failure is logged without leaking paths or credentials
<!-- AC:END -->

## Implementation Plan

1. In `LlamaCppSnapshotService._notify`, call each listener in its own `try`; on failure log a warning naming only the exception type (`type(exc).__name__`, the convention `app_lifecycle.py` and `server_lifecycle.py` use) and go on with the rest. Every caller (`_operate`'s phases, `_initialize`, `attach`, ...) routes through `_notify`, so one guard covers them all.
2. Tests in `Tests/LLM_Management/test_snapshot_service.py`, real service and real `_operate` / `_initialize`, fakes only at the server boundary (the file's `harness` client):
   - a save whose listeners raise at `validating` (after the server acknowledged) still commits its snapshot, records no failure, every listener sees every notification, and the log names the type without the canary path or credential;
   - `initialize` with raising listeners leaves its setup task without an exception and both listeners notified.
3. Show each red before the fix, then green; regenerate the diagnostic inventory row for the new log call after reading the drift.

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Approach.** `LlamaCppSnapshotService._notify` now calls each listener in its own `try`. A failure is logged as `logger.warning("Snapshot listener failed: {}", type(exc).__name__)`, and the loop goes on. This follows the type-only convention of `app_lifecycle.py`'s close errors and `server_lifecycle.py`'s `category=type(exc).__name__`; `type(exc).__name__` is also one of the diagnostic inventory's safe transforms. The exception message is never logged, because a view's message may hold paths. Every notifier routes through `_notify` (`_operate`'s phases and final notification, `_initialize`, `attach`, `refresh`, `server_stopped` and the others), so this one guard covers them all. Recorded outcomes are unchanged, because nothing a listener does reaches `_operate`'s `except` or the setup task any more.

**Tests** (`Tests/LLM_Management/test_snapshot_service.py`). Both use the real service. The only fake is the file's `harness` client at the server boundary; the harness's fixed `load_snapshot_preferences` is not on the path under test.
- `test_a_raising_listener_does_not_fail_an_acknowledged_save` runs the real `start_save` and `_operate`. Two listeners record every status and raise at `validating`, after the server has acknowledged the save. Listeners live in a set, whose order the test cannot choose, so both raise and each one is the other's "second listener". The test asserts the save commits (message None, status idle, one record), both listeners see the same statuses including `validating`, and the log names `RuntimeError` without the canary path or `api_key`.
- `test_a_raising_listener_does_not_fail_snapshot_setup` runs the real `initialize` and `_initialize` on a fresh service, as the task the app keeps in `_llamacpp_snapshot_setup_task`. It asserts the task finishes without an exception, the store is ready (`idle`), and both listeners got `["idle"]`.

**Red/green.** At base 799a8432db the save test failed with `assert 'operation_failed' is None`, and the setup test with `assert (True and RuntimeError('/Users/private-canary/...') is None)`. Temporarily moving the listener assertions first (then reverted) gave `['preparing', ..., 'awaiting_ack', 'idle'] == [..., 'validating', 'idle']` and `[] == ['idle']`. Both pass after the fix. AC #2 negative control: logging `"{}: {}", type(exc).__name__, exc` failed `assert 'private-canary' not in ...` (reverted).

**Diagnostic inventory.** One new owner row: `LLM_Management/snapshot_service.py`, count 1, TASK-494. It is the call above and logs only the type name. Regenerated with `--write`.

**Lane.** `Tests/LLM_Management/test_snapshot_service.py` is not a lane target in `derived-artifacts.yml`; from that directory only `test_vllm_profiles.py` is. The dev-light tier runs a PR's changed test files. Lane entries for the two nodes are left to the coordinator.

**Files.** `tldw_chatbook/LLM_Management/snapshot_service.py`, `Tests/LLM_Management/test_snapshot_service.py`, `Docs/security/production-diagnostic-inventory.json`.
**Checks** (branch arch/bl-snapshot-listeners on dev 799a8432db, 2026-12-17). Covering files at `-n 4`: 701 passed, 7 failed. All 7 fail identically at base with the same command: `test_snapshot_live.py::test_live_profile_setup_uses_real_isolated_bulk_save_api` and the six `test_llm_deferred_views.py` tests, all with `RecoveryRequired`. `Tests/Architecture` serial: 1614 passed, 5 skipped. `ruff check --select F` on the changed files is clean, `Tests/lint/ruff_gate.py` reports RATCHET OK, and preflight passes.

**Review r1 (2026-12-17).** `ruff format` folded the warning onto one line; the inventory row was regenerated (`--statements`: one added warning, type only). Because the guard also swallows a raising `_paint`, the snapshot manager's UI tests now fail on the "Snapshot listener failed" log line instead (autouse fixture, TASK-47108's review). The two service tests are not on a PR lane: no lane runs `Tests/LLM_Management/test_snapshot_service.py`, and the light tier selects only a PR's changed test files for this module; the nightly full run covers them.
<!-- SECTION:NOTES:END -->
