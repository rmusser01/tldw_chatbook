---
id: TASK-43320
title: 'Trace view: the o (Import trace) key ends the app'
status: Done
assignee:
  - '@claude'
created_date: '2026-11-29 15:22'
updated_date: '2026-12-06 00:27'
labels:
  - console
  - trajectory
  - errors-recovery
  - p1
dependencies: []
references:
  - tldw_chatbook/UI/Screens/trajectory_screen.py
  - scripts/textual_wait_push_census.tsv
  - Tests/UI/test_trajectory_import_ui.py
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by TASK-33621.25's triage of the W003 census on dev d7bab8ee25 (2026-11-29).

The Trace view's **o** binding (Import trace) runs `TrajectoryScreen.action_open_trace` on the message pump. That action awaits `_pick_trace_file`, which awaits `app.push_screen_wait(EnhancedFileOpen(...))`. Outside a worker, Textual 8 pushes the picker and then raises `NoActiveWorker`. TASK-34000.19 found the same failure live on the Chatbooks screen's **i**.

A Pilot probe reproduced it. The probe pushed `TrajectoryScreen(base_snapshot())` over a plain host app, left the real picker unstubbed, and pressed **o**. The screen stack ended as Screen, TrajectoryScreen, EnhancedFileOpen. `NoActiveWorker: push_screen must be run from a worker when wait_for_dismiss is True` was raised, and the app exited with return code 1.

The probe's host was a plain headless app, so TldwCli's crash handler never ran. The real app exits too. A Screen binding that is not a priority binding runs on the App's own message pump: `App._on_key` calls `_check_bindings`, which calls `run_action` (Textual 8.2.8, `textual/app.py:4341` and `:3986`). TldwCli's keep-alive for handler errors excludes that pump (`and pump is not self`, `tldw_chatbook/app_lifecycle.py:1003`), so the `NoActiveWorker` still ends the app.

Every import test (`Tests/UI/test_trajectory_import_ui.py`, `Tests/UI/test_trace_export_ui.py`, `Tests/UI/test_trace_responsive.py`) replaces `_pick_trace_file`, because "the fspicker modal is not pilot-friendly". No test reaches the real push.

Why it matters: the Console opens the Trace view, and **o** is advertised in its hints line. Pressing it ends the app.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Pressing o in the Trace view opens the trace picker without an unhandled exception; picking a trace file opens it as a read-only shared trace, and cancelling the picker leaves the Trace view as it was
- [x] #2 A test presses o with the real picker on screen, then picks a file and, separately, cancels; it is red on dev d7bab8ee25
- [x] #3 The W003 census row for TrajectoryScreen.action_open_trace is gone and scripts/check_textual_worker_contract.py passes
<!-- AC:END -->

## Implementation Plan

1. Test first with the real EnhancedFileOpen (pick + cancel).
2. Run the import in a worker (`action_open_trace` starts `_open_trace`).
3. Retire the census row.

## Implementation Notes

- `TrajectoryScreen.action_open_trace` is now sync and starts the former body, `_open_trace`, via `run_worker(group='trajectory-import', exclusive=True)`, so `push_screen_wait` has an active worker (the repo's W003 pattern). `test_trace_export_ui.py` calls `_open_trace` directly.
- Two new tests in `Tests/UI/test_trajectory_import_ui.py` press `o` with the unstubbed picker: picking a real trace file opens a read-only shared trace; dismissing leaves the Trace view unchanged. Red at base with `NoActiveWorker: push_screen must be run from a worker...`; green after.
- Census row for `action_open_trace` removed; `scripts/check_textual_worker_contract.py` passes.
- Fix round 1: dropped `group`/`exclusive` from the `run_worker` call (no test pinned them; the picker is modal and `_import_in_flight` already refuses a second import). `_open_trace` now also catches any other exception from the loader: it logs with context and shows an error notify (`markup=False`), keeping the app alive (before, a `ValueError` gave `WorkerFailed` and exit code 1). Test `test_unexpected_loader_error_keeps_the_app_alive` (real picker, patched loader) is red at a998ff82d3.

