# Design Spec: Multi-Instance Safe `AgentRunsDB` Per-Process Run Leases (`TASK-48309`)

- **Date:** 2026-12-21
- **Task:** `TASK-48309`
- **ADR:** `backlog/decisions/428-multi-instance-headless-cli-and-antigravity-interop.md` (amends ADR-244)
- **ADR required:** yes (`backlog/decisions/428-multi-instance-headless-cli-and-antigravity-interop.md`)

## Problem

`AgentRunsDB.reconcile_orphaned_runs` previously assumed a single Chatbook process per profile data directory. Opening a second terminal tab, worktree, or headless CLI process against the same `agent_runs.db` immediately flipped the first process's active `running` rows to `error` (`Interrupted by app restart`).

## Architecture

1. **Dedicated lease module (`tldw_chatbook/DB/agent_run_leases.py`):**
   - `ProcessRunLease` acquires a unique `owner_instance_id` (UUID4 hex), `host_pid` (`os.getpid()`), and `process_start_time_ns` (`time.time_ns()`), backed by a non-blocking exclusive OS advisory lock file `<db_dir>/owners/<owner_instance_id>.lock` (`fcntl.flock(LOCK_EX | LOCK_NB)` on POSIX; `msvcrt.locking(LK_NBLCK, 1)` on Windows).
   - Registers an idempotent `atexit` handler so graceful process exit unlocks and removes its own `.lock` file. Hard crashes (`SIGKILL` / `TerminateProcess`) cause the OS kernel to release the lock immediately.
   - `claim_run(owners_dir, run_id, lease)` atomically writes `<db_dir>/owners/runs/<safe_run_id>.json` recording `(run_id, owner_instance_id, host_pid, process_start_time_ns, claimed_at)` before the SQLite `INSERT INTO agent_runs` commits (rolling back the claim on DB failure).
   - `release_run_claim(owners_dir, run_id)` removes the run's claim file once `set_status` / `set_terminal_with_step` / `reconcile_orphaned_runs` transitions the run to a terminal status.
   - `is_owner_lease_live(owners_dir, owner_instance_id)` probes `<owners_dir>/<owner_instance_id>.lock` with a non-blocking lock attempt: contention means a live sibling process holds the lock; acquiring the lock means the owner crashed (the probe unlocks and unlinks the stale `.lock` file and returns `False`).
   - `filter_reconcilable_orphan_rows(...)` skips any running row whose claimed `owner_instance_id` holds a live sibling lock, and conservatively skips legacy unowned rows (`no claim file`) whenever any sibling process currently holds a live owner lock.
2. **Zero-schema-churn integration in `tldw_chatbook/DB/AgentRuns_DB.py`:**
   - Ephemeral process PID/lock ownership lives in `<db_dir>/owners/` rather than backup-validated `agent_runs.db` DDL, keeping v31 backup/recovery catalog signatures (`recovery_operations.py`) untouched.
   - `AgentRunsDB.__init__` attaches the process-wide `ProcessRunLease` (or an explicit injected `owner_lease`) for file-backed DBs.
   - `reconcile_orphaned_runs(*, force: bool = False)` uses `filter_reconcilable_orphan_rows`: startup reconciliation skips live sibling runs; explicit `force=True` also protects the caller's own live runs while reconciling crashed siblings.

## Verification

- Unit tests + real multi-process (`subprocess.Popen` + `SIGKILL`) integration tests in `Tests/DB/test_agent_runs_multi_instance_leases.py`.
- Regression check on `Tests/DB/test_agent_runs_db.py`, `Tests/DB/test_workflow_runs_migration.py`, `Tests/Architecture/test_layer_direction.py`, `Tests/Architecture/test_module_size_ratchet.py`, `ruff_gate.py`, and `mypy_gate.py`.
