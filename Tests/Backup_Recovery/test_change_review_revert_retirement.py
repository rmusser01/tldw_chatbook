"""Change-review reads and the revert write retire the worker handle they open (TASK-46190).

Without a native Undo issuer (non-POSIX), Console runs ``provider.revert`` on a
bare ``asyncio.to_thread``; its snapshot write must not leave that thread's
AgentRuns handle open.
"""

import pytest

from Tests.Backup_Recovery.test_home_citation_retirement import _run

_SCRIPT = r"""
import asyncio, sys
from pathlib import Path
from tldw_chatbook.app import TldwCli
from Tests.Backup_Recovery.test_finite_db_retirement import worker_leases
from Tests.agent_runs_owner import owned_agent_runs_db
from tldw_chatbook.Workspaces.change_review_provider import AgentRunsChangeReviewProvider
from tldw_chatbook.Workspaces.change_tracking import ChangedFile

route, outcome = sys.argv[1:]
root = Path.home()
db = owned_agent_runs_db(root / "runs.db")

class Repo:
    def changed_files(self, baseline, end):
        return [ChangedFile(path="x.txt", status="M")]
    def restore_paths(self, baseline, paths):
        return None
    def snapshot(self, label):
        return True

class Service:
    def repo_for_root(self, _root):
        return Repo()

provider = AgentRunsChangeReviewProvider(
    db=db, service=Service(), conversation_id="none", diff_display_max_lines=50
)
row = {"id": 1, "root": str(root), "baseline_sha": "a", "end_sha": "b", "run_id": "r"}

async def main():
    try:
        if route == "revert":
            # The undo-None path: change_review_screen._run_revert and
            # review_selection.run_console_turn_undo both use a bare to_thread.
            outcomes = await asyncio.to_thread(provider.revert, row, ["x.txt"])
            print("OUTCOMES", outcomes, flush=True)
        else:
            await asyncio.to_thread(provider.turn_for_run, "r")
        leases = worker_leases(db)
        print("ROUTE", route, "WORKER_LEASES", len(leases), flush=True)
        assert not leases, "worker retained lease"
        print("retired and reopened")
    finally:
        db.close()

asyncio.run(main())
"""


@pytest.mark.parametrize("route", ["revert", "turn_for_run"])
def test_change_review_worker_call_retires_its_handle(tmp_path, route):
    _run(tmp_path, route, "success", script=_SCRIPT)
