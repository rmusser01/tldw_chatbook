"""Multi-instance per-process run lease & orphan reconciliation tests (TASK-48309, ADR-428)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest

from Tests.agent_runs_owner import owned_agent_runs_db
from tldw_chatbook.DB import agent_run_leases as leases
from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB

pytestmark = pytest.mark.bootstrap_profile

_CHILD_HELPER = """
import json, os, sys, time
from pathlib import Path
from tldw_chatbook.DB import agent_run_leases as leases
from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB
from tldw_chatbook.DB.console_execution_owner import ConsoleExecutionOwner

db_path = Path(sys.argv[1])
mode = sys.argv[2]  # 'hold', 'graceful', or 'hold_lease'
if mode == "hold_lease":
    lease = leases.get_or_acquire_process_lease(db_path)
    print(json.dumps({
        "run_id": None,
        "owner_instance_id": lease.owner_instance_id,
        "host_pid": lease.host_pid,
        "lock_path": str(lease.lock_path),
    }), flush=True)
    time.sleep(60)
    sys.exit(0)

owner_lock = ConsoleExecutionOwner.acquire(db_path)
db = AgentRunsDB(db_path, execution_owner=owner_lock)
run_id = db.create_run(conversation_id="conv-child", agent_kind="primary", task="live work")
owner = db.get_run_owner(run_id)
payload = {
    "run_id": run_id,
    "owner_instance_id": owner.owner_instance_id if owner else None,
    "host_pid": owner.host_pid if owner else None,
    "lock_path": str(db._owner_lease.lock_path) if db._owner_lease else None,
}
if mode == "graceful":
    db.set_status(run_id, "done", result="completed cleanly")
    db.close()
    owner_lock.close()
    print(json.dumps(payload), flush=True)
    sys.exit(0)
# Release SQLite execution-owner lock so a sibling process can open the DB while
# this child keeps its ProcessRunLease advisory lock held alive until SIGKILL.
db.close()
owner_lock.close()
print(json.dumps(payload), flush=True)
time.sleep(60)
"""


def _spawn_child(db_path: Path, mode: str) -> tuple[subprocess.Popen[str], dict]:
    env = os.environ.copy()
    repo_root = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = repo_root + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", _CHILD_HELPER, str(db_path), mode],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    assert proc.stdout is not None
    line = proc.stdout.readline()
    if not line:
        stderr = proc.stderr.read() if proc.stderr else ""
        proc.kill()
        raise AssertionError(f"Child exited without ready JSON; stderr={stderr}")
    return proc, json.loads(line)


def test_process_lease_acquire_probe_and_graceful_release(tmp_path: Path):
    owners_dir = tmp_path / "owners"
    lease = leases.ProcessRunLease.acquire(owners_dir, register_atexit=False)
    try:
        assert lease.lock_path.exists()
        assert lease.host_pid == os.getpid()
        assert lease.process_start_time_ns > 0
        # Live lock cannot be re-acquired by a probe:
        assert leases.is_owner_lease_live(owners_dir, lease.owner_instance_id) is True
        assert leases.has_any_other_live_owner(owners_dir, self_owner_id="other") is True
    finally:
        lease.release()

    # Graceful exit deletes its lock file cleanly:
    assert not lease.lock_path.exists()
    assert leases.is_owner_lease_live(owners_dir, lease.owner_instance_id) is False


def test_concurrent_processes_never_orphan_each_others_active_runs(tmp_path: Path):
    db_path = tmp_path / "shared_agent_runs.db"
    proc, info = _spawn_child(db_path, "hold")
    try:
        child_run_id = info["run_id"]
        child_owner_id = info["owner_instance_id"]
        assert child_owner_id is not None
        assert info["host_pid"] == proc.pid
        assert Path(info["lock_path"]).exists()

        # Second process (this pytest process) opens the SAME SQLite DB while child's lease is live:
        AgentRunsDB._swept_paths.discard(str(db_path))
        db_b = owned_agent_runs_db(db_path)
        try:
            # Child's active run MUST remain 'running'!
            row = db_b.get_run(child_run_id)
            assert row is not None
            assert row["status"] == "running"

            # Process B can also create and own its own run concurrently:
            my_run_id = db_b.create_run(
                conversation_id="conv-b", agent_kind="primary", task="sibling work"
            )
            my_owner = db_b.get_run_owner(my_run_id)
            assert my_owner is not None
            assert my_owner.owner_instance_id != child_owner_id
            assert my_owner.host_pid == os.getpid()

            # Explicit forced sweep still protects BOTH live processes:
            assert db_b.reconcile_orphaned_runs(force=True) == 0
            assert db_b.get_run(child_run_id)["status"] == "running"
            assert db_b.get_run(my_run_id)["status"] == "running"

            # Now SIGKILL child (simulating hard crash with no atexit / unlock):
            if sys.platform == "win32":
                proc.kill()
            else:
                os.kill(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5.0)

            # Lock file still lingers on disk after SIGKILL, but OS kernel released the lock:
            assert Path(info["lock_path"]).exists()

            # Reconcile cleans up ONLY the crashed child's run and stale lock file,
            # while leaving Process B's own active run untouched!
            reconciled = db_b.reconcile_orphaned_runs(force=True)
            assert reconciled == 1
            assert db_b.get_run(child_run_id)["status"] == "error"
            assert db_b.get_run(child_run_id)["result"] == "Interrupted by app restart"
            assert db_b.get_run(my_run_id)["status"] == "running"
            assert not Path(info["lock_path"]).exists()
            assert db_b.get_run_owner(child_run_id) is None

            # Finishing Process B's run removes its claim file cleanly:
            assert db_b.set_status(my_run_id, "done", result="ok") is True
            assert db_b.get_run_owner(my_run_id) is None
        finally:
            db_b.close()
            leases.release_cached_process_lease(db_path)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)


def test_graceful_child_exit_removes_lock_and_claim_files(tmp_path: Path):
    db_path = tmp_path / "graceful_agent_runs.db"
    proc, info = _spawn_child(db_path, "graceful")
    proc.wait(timeout=10.0)
    assert proc.returncode == 0

    # Wait briefly for OS exit cleanup to settle
    deadline = time.monotonic() + 2.0
    while Path(info["lock_path"]).exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not Path(info["lock_path"]).exists()

    AgentRunsDB._swept_paths.discard(str(db_path))
    db = owned_agent_runs_db(db_path)
    try:
        row = db.get_run(info["run_id"])
        assert row is not None
        assert row["status"] == "done"
        assert db.get_run_owner(info["run_id"]) is None
    finally:
        db.close()
        leases.release_cached_process_lease(db_path)


def test_legacy_unowned_row_skipped_while_sibling_alive_and_reconciled_when_alone(
    tmp_path: Path,
):
    db_path = tmp_path / "legacy_unowned.db"
    # Start a live sibling process holding its advisory lease in owners_dir:
    proc, _info = _spawn_child(db_path, "hold_lease")
    try:
        # Seed a legacy unowned 'running' row (no claim file on disk) while sibling is alive:
        db_seed = owned_agent_runs_db(db_path, reconcile_on_init=False)
        legacy_run_id = db_seed.create_run(
            conversation_id="conv-legacy", agent_kind="primary"
        )
        leases.release_run_claim(leases.owners_dir_for_db(db_path), legacy_run_id)
        db_seed.close()
        leases.release_cached_process_lease(db_path)

        # While the sibling holds a live lock, legacy unowned row is skipped conservatively:
        AgentRunsDB._swept_paths.discard(str(db_path))
        db_check = owned_agent_runs_db(db_path)
        try:
            assert db_check.get_run(legacy_run_id)["status"] == "running"
        finally:
            db_check.close()
            leases.release_cached_process_lease(db_path)
    finally:
        proc.kill()
        proc.wait(timeout=5.0)

    # Once no live sibling remains, opening the DB reconciles the legacy unowned row:
    AgentRunsDB._swept_paths.discard(str(db_path))
    db_after = owned_agent_runs_db(db_path)
    try:
        assert db_after.get_run(legacy_run_id)["status"] == "error"
    finally:
        db_after.close()
        leases.release_cached_process_lease(db_path)


def test_owners_dir_is_outside_profile_db_directory_and_rejects_traversal(tmp_path: Path):
    db_path = tmp_path / "profile_dir" / "agent_runs.db"
    db_path.parent.mkdir(parents=True)
    owners_dir = leases.owners_dir_for_db(db_path)
    assert db_path.parent.resolve() not in owners_dir.resolve().parents
    assert owners_dir.resolve() != db_path.parent.resolve()

    with pytest.raises(ValueError):
        leases.ProcessRunLease.acquire(owners_dir, owner_instance_id="../escape", register_atexit=False)
    assert leases.is_owner_lease_live(owners_dir, "../escape") is False
