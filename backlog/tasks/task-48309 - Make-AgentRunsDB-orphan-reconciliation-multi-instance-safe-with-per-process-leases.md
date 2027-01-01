---
id: TASK-48309
title: 'Make AgentRunsDB orphan reconciliation multi-instance safe with per-process leases'
status: Done
assignee: []
created_date: '2026-12-21 12:10'
updated_date: '2026-12-21 13:42'
labels:
  - harness-200dev
  - gate-1
  - agents
  - stability
dependencies: []
references:
  - backlog/decisions/428-multi-instance-headless-cli-and-antigravity-interop.md
  - backlog/decisions/244-served-mobile-native-console-projection-and-remote-control.md
  - tldw_chatbook/DB/AgentRuns_DB.py
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Allow developers to run multiple concurrent `tldw-cli` terminal tabs or headless sessions against the same profile data directory without startup orphan reconciliation marking a sibling process's live agent runs as failed/orphaned.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each Chatbook process acquires a unique `owner_instance_id` backed by a non-blocking OS advisory lock file (`<data_dir>/owners/<owner_instance_id>.lock`, cross-platform POSIX `fcntl` / Windows `msvcrt`) and records `(owner_instance_id, host_pid, process_start_time_ns)` on runs it owns.
- [x] #2 `AgentRunsDB.reconcile_orphaned_runs` skips runs owned by any `owner_instance_id` whose advisory lock is currently held by a live sibling process, reconciling only runs whose owner lock is free and process is proven dead (plus legacy unowned rows when no other owner lock is held).
- [x] #3 Graceful process exit releases and removes its own lock file; hard-crash (`SIGKILL` / `TerminateProcess`) automatically releases the OS lock so the next process safely reconciles crashed runs.
- [x] #4 Multi-process integration tests verify two concurrent Chatbook instances running active agent turns against one SQLite profile never mark each other's runs as orphaned, while a killed process's run is reconciled cleanly.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/428-multi-instance-headless-cli-and-antigravity-interop.md
Reason: Amends ADR-244 single-process profile ownership with per-process advisory lock leases.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- Spec: `Docs/superpowers/specs/2026-12-21-multi-instance-agent-run-leases-design.md`
- Implemented `tldw_chatbook/DB/agent_run_leases.py`: cross-platform `ProcessRunLease` (`fcntl.flock` on POSIX, `msvcrt.locking` on Windows), atomic per-run claim files `<db_dir>/owners/runs/<run_id>.json` recording `(owner_instance_id, host_pid, process_start_time_ns)`, stale-lock detection & cleanup, `has_any_other_live_owner`, and `filter_reconcilable_orphan_rows`.
- Wired `AgentRunsDB` (`__init__`, `create_run`, `get_run_owner`, `set_status`, `set_terminal_with_step`, `reconcile_orphaned_runs(*, force=False)`) in `tldw_chatbook/DB/AgentRuns_DB.py` without perturbing the v31 backup/recovery catalog (`recovery_operations.py`) and keeping `AgentRuns_DB.py` under its 4,077-line module-size ratchet (4,067 lines).
- Verified: 4/4 passed in `Tests/DB/test_agent_runs_multi_instance_leases.py` (real multi-process concurrency, `SIGKILL` recovery, graceful exit cleanup, and legacy unowned row protection); 137/137 passed in `Tests/DB/test_agent_runs_db.py` + `Tests/DB/test_workflow_runs_migration.py`; 227/227 passed in `test_layer_direction.py` + `test_module_size_ratchet.py`; `ruff_gate.py` and `mypy_gate.py` OK.
<!-- SECTION:NOTES:END -->
