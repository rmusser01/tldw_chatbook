"""TASK-34100.5.3.2.1: run logs inside a folder bound to a workspace are backed up.

A Console run in a workspace with a read-write folder writes its run log under
``<folder>/.agent-runs/<run_id>/`` (``Agents/run_log.py::resolve_log_root``).
``agents.history`` discovery asked the workspaces database for bindings of kind
``local_filesystem``, but the registry stores ``local-filesystem``, so these
logs never reached a backup.

Every binding here is created through ``LocalWorkspaceRegistryService`` on a
real ``WorkspaceDB``, never a hand-written row. Discovery runs in a child
process on an isolated profile (``_run``), as the other owner-inventory tests do.

Fixing the query also puts the user's project folders into discovery, so the
behaviours it exposes are pinned too: a bound folder with no logs is not
evidence of prior agent use, but one that holds logs is; a bound folder that is
not there (removed, or on a volume that is gone) refuses nothing, while one
that cannot be read still refuses; only Chatbook's own dotted ``.agent-runs``
is read in a bound folder, never a project's own ``agent-runs/``; and an SSH
binding (an ``ssh://`` locator) is never read as a local root.
"""

import sys

import pytest

from Tests.Backup_Recovery.test_home_citation_retirement import _run

_SCRIPT = r"""
import os,shutil,sys,tomllib
from pathlib import Path
from Tests.network_guard import install,blocked_attempts
install()
selector=Path(os.environ['TLDW_CONFIG_PATH'])
selector.write_text('[general]\nusers_name="default_user"\n')
selector.chmod(0o600)
from tldw_chatbook.Backup_Recovery.models import DISCOVERY_CONTEXT_KEY,DiscoveryContext,discovery_context,storage_logical_id
from tldw_chatbook.Backup_Recovery.profile_paths import database_path,user_data_dir
config=tomllib.loads(selector.read_text())
config[DISCOVERY_CONTEXT_KEY]=DiscoveryContext(selector,'bound')
data=user_data_dir(config);data.mkdir(parents=True,mode=0o700,exist_ok=True)
from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
from tldw_chatbook.Workspaces.registry_service import LocalWorkspaceRegistryService
from tldw_chatbook.Agents.recovery import recovery_adapters
route=sys.argv[1]
folder=Path(os.environ['HOME']).parent/'projects'/'bound-project'
folder.mkdir(mode=0o700,parents=True)
workspaces=WorkspaceDB(database_path(config,'workspaces_db_path'),'bound-test')
registry=LocalWorkspaceRegistryService(workspaces)
registry.create_workspace(workspace_id='bound-project',name='Bound project')
binding=registry.add_folder_binding('bound-project',folder,allow_write=not route.endswith('read-only'))
assert binding.binding_kind.value=='local-filesystem',binding
if route=='ssh':
 ssh=registry.add_ssh_binding('bound-project','ssh://dev/srv/app',ssh_bin=os.environ['FAKE_SSH'])
 assert ssh.binding_kind.value=='ssh-filesystem',ssh
workspaces.close()
log=folder/'.agent-runs'/'run-1'/'events.jsonl'
runs=database_path(config,'chachanotes_db_path').parent/'agent_runs.db'
history=route in ('logs','ssh','removed-with-history')
if history:
 from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB
 AgentRunsDB(runs).close()
if route in ('logs','ssh','logs-no-history'):
 log.parent.mkdir(parents=True)
 log.write_text('{"run_id":"run-1"}\n')
elif route=='own-agent-runs':
 own=folder/'agent-runs'
 own.mkdir()
 (own/'harness.py').write_text("print('my own agent harness')\n")
 (own/'latest').symlink_to(own/'harness.py')
elif route.startswith('removed-parent'):
 shutil.rmtree(folder.parent)
elif route.startswith('removed'):
 shutil.rmtree(folder)
elif route=='unreadable-parent':
 folder.parent.chmod(0)
try:
 items=recovery_adapters()[0].discover(config)
finally:
 if route=='unreadable-parent':
  folder.parent.chmod(0o700)
by_path={i.path:i for i in items if i.path is not None}
issues=[i for i in items if i.path is None]
bound=[i for i in items if i.path is not None and folder in (i.path,*i.path.parents)]
if route=='unreadable-parent':
 # Only a folder that is not there reads as unused; one that exists but
 # cannot be read still refuses rather than silently becoming "nothing".
 assert bound and {i.status for i in bound}=={'unavailable'},bound
 print('retired and reopened');sys.exit(0)
if route=='logs-no-history':
 # A bound folder that holds run logs IS evidence of prior agent use: a
 # backup of those logs without agent_runs.db must say the history is missing.
 assert by_path[log].status=='included',by_path.get(log)
 expected=storage_logical_id(discovery_context(config),'agents.history','db.agent_runs')
 assert [(i.status,i.logical_id) for i in issues]==[('missing_required',expected)],issues
 assert not runs.exists()
 assert not blocked_attempts()
 print('retired and reopened');sys.exit(0)
assert issues==[],issues
assert not any(i.status in {'unavailable','unsupported','missing_required'} for i in items),items
assert not any('ssh:' in str(i.path) or str(i.path).startswith('/srv') for i in items),items
if route in ('logs','ssh'):
 assert by_path[log].status=='included',by_path.get(log)
 assert by_path[log.parent].status=='included_directory',by_path.get(log.parent)
else:
 # No logs, or no folder: the leaf is recorded as unused, nothing blocks.
 assert bound and {i.status for i in bound}=={'unused'},bound
 # Only Chatbook's own dotted run-log folder is read in a bound folder; a
 # project's own agent-runs/ is the user's content, never agents.history.
 assert {i.path for i in bound}=={folder/'.agent-runs'},bound
assert runs.exists()==history
assert not blocked_attempts()
print('retired and reopened')
"""


def _fake_ssh(tmp_path):
    """``ssh -G`` stand-in: ``add_ssh_binding`` runs only a local config dump."""
    (tmp_path / "bin").mkdir()
    script = tmp_path / "bin" / "fake-ssh"
    script.write_text(
        "#!/bin/sh\n"
        "printf 'hostname devbox.example.com\\nport 22\\nuser dev\\n'\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    return script


def test_a_bound_folders_run_logs_are_discovered_for_backup(tmp_path):
    """AC#1/#3: the leaf under the bound folder is included, beside the sandbox's."""
    _run(tmp_path, "logs", "unused", script=_SCRIPT)


@pytest.mark.skipif(sys.platform == "win32", reason="the ssh -G stand-in is a sh script")
def test_an_ssh_binding_is_not_read_as_a_local_root(tmp_path, monkeypatch):
    """AC#2: only ``local-filesystem`` bindings are local roots. An ``ssh://``
    locator would fail the absolute-path check and make every backup refuse."""
    monkeypatch.setenv("FAKE_SSH", str(_fake_ssh(tmp_path)))
    _run(tmp_path, "ssh", "unused", script=_SCRIPT)


def test_a_bound_folder_with_no_run_logs_is_not_evidence_of_agent_use(tmp_path):
    """Binding a folder before the first Console run creates no agent_runs.db
    (it is created lazily), so a bound folder without logs must not make the
    missing run history ``missing_required`` and refuse every backup."""
    _run(tmp_path, "empty", "unused", script=_SCRIPT)


@pytest.mark.parametrize("route", ["removed", "removed-with-history"])
def test_a_removed_bound_folder_refuses_nothing(tmp_path, route):
    """A project folder the user deleted holds no logs to keep: its leaves are
    ``unused``, never an ``unavailable`` row that blocks capture, whether or
    not the profile has run history."""
    _run(tmp_path, route, "unused", script=_SCRIPT)


@pytest.mark.parametrize("route", ["removed-parent", "removed-parent-read-only"])
def test_a_bound_folder_whose_parent_is_gone_refuses_nothing(tmp_path, route):
    """A folder on a volume that is gone (an unplugged drive), read-write or
    read-only, was never captured: like a removed folder it is ``unused``,
    not an ``unavailable`` row that blocks every backup. (A folder an earlier
    backup registered is refused by storage admission instead,
    TASK-34100.16.1.4.)"""
    _run(tmp_path, route, "unused", script=_SCRIPT)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
def test_a_bound_folder_that_cannot_be_read_still_refuses(tmp_path):
    """Negative control: only genuine absence reads as unused. A folder that
    exists behind an unreadable parent stays ``unavailable``."""
    _run(tmp_path, "unreadable-parent", "unused", script=_SCRIPT)


def test_a_bound_folders_logs_without_run_history_report_it_missing(tmp_path):
    """The positive half of the evidence rule (review g11-te-1): a bound
    folder that holds run logs while agent_runs.db is absent still reports
    ``db.agent_runs`` as ``missing_required``."""
    _run(tmp_path, "logs-no-history", "unused", script=_SCRIPT)


def test_a_projects_own_agent_runs_folder_is_not_backed_up(tmp_path):
    """A bound project's own ``agent-runs/`` (here with a symlink) is the
    user's content: Chatbook writes only the dotted ``.agent-runs`` there
    (TASK-1270), so the undotted name is not read in a bound folder, is not
    evidence of agent use, and blocks nothing (review g11-r1-F2)."""
    _run(tmp_path, "own-agent-runs", "unused", script=_SCRIPT)
