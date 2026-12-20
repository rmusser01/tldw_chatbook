# Tests/Agents/test_run_log_sandbox_isolation.py
"""Final-review CRITICAL 2: the sandbox-fallback log must stay invisible to
the generic file tools.

When no read-write workspace folder is bound -- confirmed the REAL default
by a live probe (see Task 8's live-probe finding in the SDD progress log) --
`resolve_log_root()` falls back to `_tool_sandbox_root()`, which is EXACTLY
the root `glob_files`/`grep_files` are rooted at (spec §9.4: those two tools
glob/grep the sandbox root directly and never consult `allowed_file_roots`,
unlike `read_file`). Because §9.1 deliberately made the log directory name
undotted (`agent-runs`) so it reads as a user-visible artifact inside a
BOUND WORKSPACE folder, `_is_hidden_within` does not exclude it -- and that
same undotted name, reached via the sandbox fallback instead, is a plain
directory those two tools happily enumerate and read. A spawned sub-agent
inherits its parent's tool allow-list (`spawn`'s default in
agent_service.py), so a child running `grep_files` could read its PARENT's
entire log, directly contradicting `spawn_subagent`'s promise ("It sees
only the task text you pass") and bypassing `search_run_log`'s own
primary-only gate (Task 6) entirely -- through a completely different pair
of tools.

Original fix: `bind()` dotted the directory name (`.agent-runs`)
specifically in the sandbox-fallback case, reported by `resolve_log_root()`
itself via a thread-local side channel (`run_log._root_kind`) rather than
guessed by inspecting the resolved path's name.

TASK-1270 (2026-07-28): that sandbox-only conditional was correct when
written but rested on a premise -- that a BOUND WORKSPACE folder is safe
undotted because `glob_files`/`grep_files` cannot reach it -- that TASK-850
made false (both tools now resolve every `allowed_file_roots()` entry, not
just the sandbox). `bind()` now dots the directory name
UNCONDITIONALLY -- in both the sandbox-fallback and the bound-workspace
case -- and the `_root_kind` side channel referenced above was deleted as
part of that fix; it existed only to report which branch naming should
follow, which stopped mattering once naming stopped depending on the
branch. See `test_bound_workspace_folder_also_gets_dotted_and_hidden_from_
grep` below and `Tests/Agents/test_run_log_workspace_isolation.py` for the
workspace-case coverage this added. Dotting still does not break
`search_run_log`'s own reader (`run_log_search.load_records` globs the
directory directly, never through `validate_path`/`_is_hidden_within`) --
it only removes the directory from what `glob_files`/`grep_files`/
`read_file` can see, which is exactly the intent. A dotted directory
remains fully visible to the *user* (`ls -a`, editors, git) regardless of
which root it lands under.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from tldw_chatbook.Agents.agent_models import (
    RUN_DONE,
    SPAWN_TOOL_NAME,
    AgentConfig,
    RunBudget,
)
from tldw_chatbook.Agents.agent_service import AgentService
from tldw_chatbook.Agents.run_log import RunLogWriter
from tldw_chatbook.Agents.tool_catalog import BuiltinToolProvider, ToolCatalogRegistry
from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB

from Tests.Agents.test_agent_service import FleetChat, verbatim
from Tests.Agents.conftest import join_fleet_children
from tldw_chatbook.Tools.file_operation_tools import GrepFiles


class _AllowGate:
    """Bypasses BuiltinToolProvider's approval machinery for these tests.

    `grep_files` carries the "reads" risk tag, which floors it to `ask`
    under the real gate. These tests care about path-level containment
    (can `grep_files` even SEE the log directory), not the approval round
    trip, so the provider is handed a gate that always allows.
    """

    def check(self, tool, run_id):
        return None


def _fallback_seams(monkeypatch, sandbox: Path):
    """Simulate the REAL default configuration: no rw workspace folder bound.

    Both `resolve_log_root()` (via its own local imports) and
    `GrepFiles.execute` (a bare module-level reference) resolve
    `_tool_sandbox_root` dynamically from `file_operation_tools` at call
    time, so patching the one module attribute redirects both consumers to
    the SAME sandbox directory -- exactly the real-world condition this
    finding depends on.
    """
    import tldw_chatbook.Tools.file_operation_tools as file_tools
    import tldw_chatbook.Tools.workspace_file_roots as ws_roots

    sandbox.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(file_tools, "_tool_sandbox_root", lambda: sandbox)
    monkeypatch.setattr(
        ws_roots,
        "allowed_file_roots",
        lambda write=False, sandbox_root=None: (sandbox,),
    )


def _grep(pattern: str) -> list[dict]:
    result = asyncio.run(GrepFiles().execute(pattern=pattern))
    return result.get("matches", [])


def test_sandbox_fallback_directory_is_dotted_and_hidden_from_grep(
    tmp_path, monkeypatch
):
    sandbox = tmp_path / "sandbox"
    _fallback_seams(monkeypatch, sandbox)

    # Positive control FIRST: prove grep_files genuinely scans this sandbox
    # before trusting a "no matches" result below for the log directory --
    # a plain, non-hidden file's content IS found.
    (sandbox / "control.txt").write_text("CONTROL_MARKER_9f1c\n", encoding="utf-8")
    assert _grep("CONTROL_MARKER_9f1c"), (
        "positive control failed: grep_files must find visible sandbox content"
    )

    # The real writer, default dir_name, REAL bind() naming logic -- no
    # dir_name override, so this exercises exactly what a production run
    # does under the sandbox fallback.
    writer = RunLogWriter()
    writer.bind("run-secret")
    assert writer.is_active, "writer must still activate under the fallback"
    assert writer.log_dir is not None
    assert writer.log_dir.parent.name == ".agent-runs", (
        f"expected the dotted fallback directory name, got "
        f"{writer.log_dir.parent.name!r}"
    )
    writer.append(
        run_id="run-secret",
        kind="primary",
        type="model",
        content="PARENT_SECRET_API_KEY=sk-live-abc123",
    )

    assert _grep("PARENT_SECRET_API_KEY") == [], (
        "grep_files must not be able to read the sandbox-fallback run log"
    )


def test_workspace_folder_inside_the_sandbox_is_dotted_and_hidden_from_grep(
    tmp_path, monkeypatch
):
    """task-1251 / F8 (Qodo #8, PR #1066 review): the edge case the
    fallback-branch-only dotting decision missed -- a bound READ-WRITE
    workspace folder whose resolved path lies INSIDE the sandbox root (a
    deliberate but unusual binding; `add_folder_binding` has no guard
    against it). `resolve_log_root()` takes the "workspace" branch here
    (NOT the sandbox-fallback branch), so the pre-fix flag-only decision
    would have kept the undotted name -- reproducing the exact
    `PARENT_SECRET_API_KEY` disclosure `test_sandbox_fallback_directory_is_
    dotted_and_hidden_from_grep` above guards against, just reached through
    the other branch. Mirrors that test's plant-a-secret-and-grep shape
    (task-1251 AC #3) but through a WORKSPACE folder binding, not the
    no-workspace fallback.
    """
    import tldw_chatbook.Tools.file_operation_tools as file_tools
    import tldw_chatbook.Tools.workspace_file_roots as ws_roots

    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    workspace = sandbox / "bound-workspace"  # INSIDE the sandbox root
    workspace.mkdir()
    monkeypatch.setattr(file_tools, "_tool_sandbox_root", lambda: sandbox)
    monkeypatch.setattr(
        ws_roots,
        "allowed_file_roots",
        lambda write=False, sandbox_root=None: (sandbox, workspace),
    )

    # Positive control: grep_files genuinely scans the sandbox (which is
    # what GrepFiles roots at, per §9.4 -- it never consults
    # allowed_file_roots and so has no idea a workspace folder is bound at
    # all), including this nested workspace directory.
    (workspace / "control.txt").write_text("CONTROL_MARKER_2b7e\n", encoding="utf-8")
    assert _grep("CONTROL_MARKER_2b7e"), (
        "positive control failed: grep_files must find visible content "
        "nested under the sandbox root"
    )

    writer = RunLogWriter()
    writer.bind("run-secret")
    assert writer.is_active, "writer must still activate for this binding"
    assert writer.log_dir is not None
    assert writer.log_dir.parent.name == ".agent-runs", (
        f"a workspace folder resolving inside the sandbox root must still "
        f"get the DOTTED name; got {writer.log_dir.parent.name!r}"
    )
    # TASK-47900 (ADR-414): the log is under the sandbox, never the folder.
    assert writer.log_dir.parent.parent == sandbox

    writer.append(
        run_id="run-secret",
        kind="primary",
        type="model",
        content="PARENT_SECRET_API_KEY=sk-live-xyz789",
    )

    assert _grep("PARENT_SECRET_API_KEY") == [], (
        "grep_files must not be able to read the run log through a "
        "workspace folder bound inside the sandbox root"
    )


def test_bound_workspace_folder_also_gets_dotted_and_hidden_from_grep(
    tmp_path, monkeypatch
):
    """TASK-1270 (2026-07-28): formerly
    `test_bound_workspace_folder_keeps_the_undotted_name`, which pinned the
    directory staying UNDOTTED for a bound workspace folder (not the
    sandbox fallback) as "the fix must not regress ... by dotting
    unconditionally". That was CORRECT when written: at the time,
    `glob_files`/`grep_files` globbed `_tool_sandbox_root()` alone and
    could not reach a workspace folder root at all, so undotted there cost
    nothing. TASK-850 invalidated that premise (both tools now resolve
    every `allowed_file_roots()` entry), which is exactly what this file's
    other tests reproduce for a nested-in-sandbox workspace folder above.
    This is the plain, NOT-nested case -- a genuine sibling-of-sandbox
    workspace folder, the common real-world binding -- and it must now get
    the SAME dotted, hidden-from-grep treatment: the security property
    (a sub-agent cannot reach the parent's log) must hold regardless of
    which root the log landed under, so this test now pins THAT invariant
    rather than the superseded naming choice.
    """
    import tldw_chatbook.Tools.file_operation_tools as file_tools
    import tldw_chatbook.Tools.workspace_file_roots as ws_roots

    sandbox = tmp_path / "sandbox"
    workspace = tmp_path / "workspace"
    sandbox.mkdir()
    workspace.mkdir()
    monkeypatch.setattr(file_tools, "_tool_sandbox_root", lambda: sandbox)
    # GrepFiles/GlobFiles resolve `allowed_file_roots` via a name bound at
    # `file_operation_tools` IMPORT time, a separate binding from
    # `workspace_file_roots.allowed_file_roots` -- both must be patched for
    # the positive control below to genuinely exercise the workspace root
    # (see Tests/Agents/test_run_log_workspace_isolation.py's
    # `_workspace_seams` docstring for the full explanation).
    fake_roots = lambda write=False, sandbox_root=None: (sandbox, workspace)
    monkeypatch.setattr(ws_roots, "allowed_file_roots", fake_roots)
    monkeypatch.setattr(file_tools, "allowed_file_roots", fake_roots)

    # Positive control FIRST: prove grep_files genuinely scans this
    # workspace folder before trusting a "no matches" result below.
    (workspace / "control.txt").write_text("CONTROL_MARKER_b4e1\n", encoding="utf-8")
    assert _grep("CONTROL_MARKER_b4e1"), (
        "positive control failed: grep_files must find visible workspace content"
    )

    writer = RunLogWriter()
    writer.bind("run-1")
    assert writer.is_active
    assert writer.log_dir.parent.name == ".agent-runs", (
        f"a genuinely bound workspace folder must now get the DOTTED name "
        f"too; got {writer.log_dir.parent.name!r}"
    )
    # TASK-47900 (ADR-414): the log is under the sandbox, never the folder.
    assert writer.log_dir.parent.parent == sandbox

    writer.append(
        run_id="run-1",
        kind="primary",
        type="model",
        content="PARENT_SECRET_API_KEY=sk-live-bound123",
    )
    assert _grep("PARENT_SECRET_API_KEY") == [], (
        "grep_files must not be able to read the run log through a "
        "genuinely bound (non-nested) workspace folder"
    )


def _fence(name, args):
    return f"```tool_call\n{json.dumps({'name': name, 'arguments': args})}\n```"


def _svc_fence(name, args):
    return {"choices": [{"message": {"content": _fence(name, args)}}]}


def test_spawned_subagent_cannot_read_parents_log_via_grep_files(tmp_path, monkeypatch):
    """Reproduces the reviewer's finding directly through a live run: the
    PARENT's own turn embeds a secret (captured verbatim into its "model"
    log record before any tool dispatch), it spawns a child, and the child
    tries to read the secret back out through `grep_files` -- a tool it
    inherits through the ordinary allow-list, completely independent of
    `search_run_log`'s own primary-only gate.
    """
    sandbox = tmp_path / "sandbox"
    _fallback_seams(monkeypatch, sandbox)

    import tldw_chatbook.config as config_module

    def fake_get_cli_setting(section, key=None, default=None):
        if section == "tools" and key == "grep_files_enabled":
            return True
        return default

    monkeypatch.setattr(config_module, "get_cli_setting", fake_get_cli_setting)

    db = AgentRunsDB(tmp_path / "runs.db", client_id="t")
    reg = ToolCatalogRegistry()
    reg.register_provider(BuiltinToolProvider(gate=_AllowGate()))

    secret = "PARENT_SECRET_API_KEY=sk-live-abc123"
    task = "search the sandbox for anything interesting"
    # PR2a Task 6.5: the fleet is ON by default, so the child runs on its
    # own thread -- one ordered queue is no longer deterministic. Addressed
    # per agent instead; the replies themselves are unchanged.
    chat = FleetChat(
        [
            {
                "choices": [
                    {
                        "message": {
                            "content": (
                                f"Noting {secret} before delegating.\n"
                                + _fence(SPAWN_TOOL_NAME, {"task": task})
                            )
                        }
                    }
                ]
            },
            {"choices": [{"message": {"content": "done"}}]},  # parent's answer
        ],
        {
            task: [
                _svc_fence("grep_files", {"pattern": "PARENT_SECRET"}),  # child tries
                {
                    "choices": [{"message": {"content": "found nothing"}}]
                },  # child's answer
            ]
        },
        reply=verbatim,
    )

    service = AgentService(db, reg, chat_call=chat)
    _rid, outcome = service.run_turn(
        conversation_id="c1",
        messages=[{"role": "user", "content": "go"}],
        config=AgentConfig(
            model="m",
            system_prompt="s",
            allowed_tools=("calculator", SPAWN_TOOL_NAME, "grep_files"),
            budget=RunBudget(),
        ),
        api_endpoint="llama_cpp",
    )
    join_fleet_children(service)  # PR3a-1 Task 2: the child outlives the turn
    assert outcome.status == RUN_DONE

    # The child's own persisted tool_result for its grep_files call must
    # never contain the parent's secret.
    child_runs = [r for r in db.list_runs("c1") if r["agent_kind"] == "subagent"]
    assert len(child_runs) == 1
    tool_results = [
        s["result"] for s in child_runs[0]["steps"] if s["kind"] == "tool_result"
    ]
    assert tool_results, "expected the child's grep_files tool_result step"
    assert not any(secret in r or "PARENT_SECRET" in r for r in tool_results)
