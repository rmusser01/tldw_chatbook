# Tests/Agents/test_run_log_workspace_isolation.py
"""TASK-1270: the run log in a BOUND WORKSPACE folder must be unreadable by
sub-agents through `glob_files`/`grep_files`, exactly like the
sandbox-fallback case covered by `test_run_log_sandbox_isolation.py`.

`RunLogWriter.bind()` used to dot the log directory name (`.agent-runs`,
excluded from `glob_files`/`grep_files` by `_is_hidden_within`) ONLY when
`resolve_log_root()` resolved via the SANDBOX FALLBACK. When a read-write
workspace folder was bound instead, the directory stayed undotted
(`agent-runs`), on a premise recorded in the design spec §9.4 and in
`run_log.py`'s own comments that was CORRECT when it was written:
`glob_files`/`grep_files` globbed `_tool_sandbox_root()` alone and could not
reach a workspace folder root at all.

TASK-850 ("Scope glob_files and grep_files to workspace folder roots")
invalidated that premise: both tools now resolve every root
`allowed_file_roots()` returns -- the sandbox AND every bound workspace
folder -- via `_iter_candidates_across_roots`
(`tldw_chatbook/Tools/file_operation_tools.py`, `GlobFiles.execute`/
`GrepFiles.execute`). An undotted workspace-folder log became reachable by
a sub-agent (which inherits its parent's tool allow-list, `spawn`'s default
in `agent_service.py`) through them -- the exact disclosure the
sandbox-fallback dotting was introduced to prevent, reopened for the
workspace case by an unrelated change landing on `dev`.

FIX (TASK-1270, 2026-07-28): `bind()` now dots the directory name
UNCONDITIONALLY -- in both the sandbox-fallback and the bound-workspace
case -- deleting the sandbox-vs-workspace conditional entirely, so the
tests below assert the invariant as ordinary (non-`xfail`) tests. See the
module-level comment above `DEFAULT_DIR_NAME` in `run_log.py` for the full
history, and `task-1270-report.md` at the repository root for the record
of the blocked interim state this superseded.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from tldw_chatbook.Agents.agent_models import (
    RUN_DONE,
    SPAWN_TOOL_NAME,
    AgentConfig,
    RunBudget,
)
from tldw_chatbook.Agents import run_log as run_log_module
from tldw_chatbook.Agents.agent_service import AgentService
from tldw_chatbook.Agents.run_log import RunLogWriter
from tldw_chatbook.Agents.run_log_format import RunLogRecord, encode_record
from tldw_chatbook.Agents.run_log_search import load_records
from tldw_chatbook.Agents.tool_catalog import BuiltinToolProvider, ToolCatalogRegistry
from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB

from Tests.Agents.conftest import join_fleet_children
from Tests.Agents.test_agent_service import FleetChat, verbatim
from tldw_chatbook.Tools.file_operation_tools import GlobFiles, GrepFiles


class _AllowGate:
    """Bypasses BuiltinToolProvider's approval machinery for these tests.

    `grep_files`/`glob_files` carry the "reads" risk tag, which floors them
    to `ask` under the real gate. These tests care about path-level
    containment (can the tool even SEE the log directory), not the
    approval round trip.
    """

    def check(self, tool, run_id):
        return None


def _workspace_seams(monkeypatch, sandbox: Path, workspace: Path) -> None:
    """Simulate a genuinely bound READ-WRITE workspace folder, OUTSIDE the
    sandbox root -- the common, real-world binding. (The case where a
    bound folder happens to nest INSIDE the sandbox root is a separate,
    already-fixed edge case covered by
    `test_run_log_sandbox_isolation.py::test_workspace_folder_inside_the_
    sandbox_is_dotted_and_hidden_from_grep`.)

    `resolve_log_root()` resolves `allowed_file_roots` via a LOCAL import
    inside its own function body, so patching `workspace_file_roots`'s
    module attribute is enough to redirect it. `GlobFiles.execute`/
    `GrepFiles.execute` instead call a NAME bound once at
    `file_operation_tools` IMPORT time (`from .workspace_file_roots import
    allowed_file_roots` at the top of that module) -- patching only
    `workspace_file_roots.allowed_file_roots` leaves that early-bound
    reference untouched (confirmed empirically: the two names are
    different objects after patching only one), so this ALSO patches
    `file_operation_tools.allowed_file_roots` directly. Both tools resolve
    `_tool_sandbox_root` as a same-module global lookup, so patching that
    one attribute (on `file_operation_tools`) does redirect every
    consumer, unlike `allowed_file_roots`.
    """
    import tldw_chatbook.Tools.file_operation_tools as file_tools
    import tldw_chatbook.Tools.workspace_file_roots as ws_roots

    sandbox.mkdir(parents=True, exist_ok=True)
    workspace.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(file_tools, "_tool_sandbox_root", lambda: sandbox)

    def fake_roots(write=False, sandbox_root=None):
        return sandbox, workspace

    monkeypatch.setattr(ws_roots, "allowed_file_roots", fake_roots)
    monkeypatch.setattr(file_tools, "allowed_file_roots", fake_roots)


def test_explicit_console_resolution_keeps_the_log_in_the_chat_scratch(
    tmp_path,
    monkeypatch,
):
    """TASK-47900 (ADR-417): this used to pin the writable workspace folder
    as the Console's log root; the log now stays in the chat's scratch."""
    from tldw_chatbook.Tools import workspace_file_roots as ws_roots

    scratch = tmp_path / "chat"
    workspace = tmp_path / "workspace"
    scratch.mkdir()
    workspace.mkdir()
    observed = {}

    def roots(*, write, sandbox_root):
        observed["write"] = write
        observed["sandbox_root"] = sandbox_root
        observed["workspace_id"] = ws_roots.current_run_workspace_id()
        return scratch, workspace

    monkeypatch.setattr(ws_roots, "allowed_file_roots", roots)

    resolved = run_log_module.resolve_log_root(
        sandbox_root=scratch,
        workspace_id="ws-a",
    )

    assert resolved == scratch
    assert observed == {
        "write": True,
        "sandbox_root": scratch.resolve(),
        "workspace_id": "ws-a",
    }


def _grep(pattern: str) -> list[dict]:
    result = asyncio.run(GrepFiles().execute(pattern=pattern))
    return result.get("matches", [])


def _glob(pattern: str) -> list[str]:
    result = asyncio.run(GlobFiles().execute(pattern=pattern))
    return result.get("matches", [])


def _fence(name: str, args: dict) -> str:
    return f"```tool_call\n{json.dumps({'name': name, 'arguments': args})}\n```"


def _plant_legacy_record(run_dir: Path, run_id: str, content: str) -> None:
    """Write one on-disk segment, in the writer's own wire format.

    Simulates what an EARLIER version of `RunLogWriter` (pre-migration,
    undotted directory) already left on disk -- a single-segment run
    directory with one record -- without going through `RunLogWriter`
    itself, so the fixture stays independent of the code under test.

    Args:
        run_dir: The run's log directory to create (e.g.
            ``<root>/agent-runs/<run_id>``).
        run_id: The run id recorded in the planted record's header.
        content: The record's full content (e.g. a planted secret).
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    record = RunLogRecord(
        number=1,
        run_id=run_id,
        kind="primary",
        type="model",
        ts="2026-01-01T00:00:00.000000Z",
        content=content,
    )
    (run_dir / "logs.0001.txt").write_bytes(encode_record(record))


def test_bound_workspace_folder_log_is_hidden_from_grep_and_glob(tmp_path, monkeypatch):
    """AC #1 / AC #6: a sub-agent must not be able to reach its parent's
    run log via `grep_files` (content) or `glob_files` (path) once the log
    lands in a genuinely bound workspace folder.

    The assertions below check only the tools' OUTCOME (can the
    secret/path be recovered), not any internal detail of how
    `resolve_log_root`/`bind` picked the directory name -- so this keeps
    pinning the invariant even if root resolution is reimplemented
    entirely.

    Args:
        tmp_path: Pytest-provided temporary directory, used as the parent
            of the fake sandbox and workspace roots.
        monkeypatch: Pytest fixture used to redirect root resolution to
            those fake roots.
    """
    sandbox = tmp_path / "sandbox"
    workspace = tmp_path / "genuine-workspace"
    _workspace_seams(monkeypatch, sandbox, workspace)

    # Positive control FIRST: prove grep_files/glob_files genuinely scan
    # this workspace folder before trusting a "no matches" result below.
    (workspace / "control.txt").write_text("CONTROL_MARKER_7d2a91\n", encoding="utf-8")
    assert _grep("CONTROL_MARKER_7d2a91"), (
        "positive control failed: grep_files must find visible workspace content"
    )
    assert any("control.txt" in m for m in _glob("**/*")), (
        "positive control failed: glob_files must find visible workspace content"
    )

    writer = RunLogWriter()
    writer.bind("run-secret")
    assert writer.is_active, "writer must activate for a bound workspace folder"
    assert writer.log_dir is not None

    secret = "PARENT_SECRET_API_KEY=sk-live-workspace789"
    writer.append(run_id="run-secret", kind="primary", type="model", content=secret)

    assert _grep("PARENT_SECRET_API_KEY") == [], (
        "grep_files must not be able to read the run log through a "
        "genuinely bound workspace folder"
    )
    leaked_paths = [m for m in _glob("**/*") if str(writer.log_dir) in m]
    assert leaked_paths == [], (
        f"glob_files must not be able to enumerate the run log's files "
        f"through a genuinely bound workspace folder; got {leaked_paths!r}"
    )


#: Default and configured run-log names, undotted and dotted (ADR-417).
_RUN_LOG_DIRS = ["agent-runs", ".agent-runs", "custom-logs", ".custom-logs"]


def _configure_log_dir_name(monkeypatch, name="custom-logs"):
    real = run_log_module._setting
    monkeypatch.setattr(
        run_log_module,
        "_setting",
        lambda key, default: name if key == "run_log_dir_name" else real(key, default),
    )


def _plant_run_log_tree(folder: Path, dir_name: str) -> tuple[str, Path]:
    secret = f"RUN_LOG_SECRET_{dir_name.strip('.').replace('-', '_')}"
    _plant_legacy_record(folder / dir_name / "old-run", "old-run", secret)
    (folder / "visible.txt").write_text("VISIBLE_CONTROL_3e1a\n", encoding="utf-8")
    # Positive control: only the top-level tree is excluded, never a deeper
    # folder that happens to share the name.
    nested = folder / "src" / dir_name / "notes.txt"
    nested.parent.mkdir(parents=True)
    nested.write_text("VISIBLE_CONTROL_nested\n", encoding="utf-8")
    return secret, folder / dir_name / "old-run" / "logs.0001.txt"


@pytest.mark.parametrize("dir_name", _RUN_LOG_DIRS)
def test_builtin_file_tools_cannot_read_a_run_log_tree_in_a_bound_folder(
    tmp_path, monkeypatch, dir_name
):
    """Review of TASK-47900: an old run-log tree left at the top of a bound
    folder (no longer renamed there) is unreadable to read_file,
    list_directory, grep_files and glob_files through exact-path binding
    exclusions, dotted or not, default or configured name. The run-log
    reader still finds the same log."""
    import tldw_chatbook.Tools.file_operation_tools as fot
    import tldw_chatbook.Tools.workspace_file_roots as wfr
    from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
    from tldw_chatbook.Tools.file_operation_tools import (
        ListDirectoryTool,
        ReadFileTool,
    )
    from tldw_chatbook.Workspaces import LocalWorkspaceRegistryService

    if "custom" in dir_name:  # the reader looks under the configured name
        _configure_log_dir_name(monkeypatch)
    registry = LocalWorkspaceRegistryService(
        WorkspaceDB(tmp_path / "ws.sqlite", client_id="t")
    )
    registry.ensure_default_workspace()
    registry.create_workspace(workspace_id="ws-a", name="A")
    folder, sandbox = tmp_path / "project", tmp_path / "sandbox"
    folder.mkdir()
    sandbox.mkdir()
    registry.add_folder_binding("ws-a", folder)
    monkeypatch.setattr(wfr, "_registry_factory", lambda: registry)
    monkeypatch.setattr(fot, "_resolve_sandbox_config", lambda: str(sandbox))
    secret, log_file = _plant_run_log_tree(folder, dir_name)

    with wfr.run_workspace("ws-a"):
        read = asyncio.run(ReadFileTool().execute(file_path=str(log_file)))
        listing = asyncio.run(
            ListDirectoryTool().execute(
                directory_path=str(folder), recursive=True, include_hidden=True
            )
        )
        found = _grep("RUN_LOG_SECRET|VISIBLE_CONTROL")
        globbed = _glob("**/*")

    assert read.get("error") and secret not in json.dumps(read)
    names = [entry["path"] for entry in listing["entries"]]
    assert "visible.txt" in names
    assert not [n for n in names if n.split("/")[0] == dir_name]
    assert f"src/{dir_name}/notes.txt" in names
    # grep and glob skip every dotted component anyway (ADR-300 is fs_* only).
    nested = [] if dir_name.startswith(".") else ["VISIBLE_CONTROL_nested"]
    assert sorted(m["line"] for m in found) == ["VISIBLE_CONTROL_3e1a", *nested]
    assert any(m.endswith("visible.txt") for m in globbed)
    assert bool(nested) == any(
        m.endswith(f"src/{dir_name}/notes.txt") for m in globbed
    )
    assert not [m for m in globbed if "old-run" in m]
    log_dir = run_log_module.resolve_existing_log_dir(
        "old-run", root=sandbox, extra_roots=(folder,)
    )
    assert log_dir == log_file.parent, "the run-log reader must still find it"
    assert secret in json.dumps([r.content for r in load_records(log_dir)])


@pytest.mark.parametrize("dir_name", _RUN_LOG_DIRS)
def test_fs_tools_cannot_read_a_run_log_tree_in_their_root(
    tmp_path, monkeypatch, dir_name
):
    """Review of TASK-47900: fs_read, fs_list, fs_grep and fs_glob allow
    hidden paths (ADR-300), so the executor itself excludes the run-log
    trees at the top of every local root: a bound folder or the chat's
    scratch, where the Console now logs."""
    from Tests.Agents.test_local_tool_provider import make_provider
    from tldw_chatbook.Agents import local_tool_provider

    _configure_log_dir_name(monkeypatch)
    monkeypatch.setattr(local_tool_provider, "get_cli_setting", lambda *a, **k: False)
    secret, _log_file = _plant_run_log_tree(tmp_path, dir_name)
    provider = make_provider(root=tmp_path, use_default_executor=True)

    read = provider.invoke(
        "local:fs_read", {"path": f"{dir_name}/old-run/logs.0001.txt"}
    )
    listing = provider.invoke("local:fs_list", {"path": "."})
    found = provider.invoke(
        "local:fs_grep",
        {"pattern": "RUN_LOG_SECRET|VISIBLE_CONTROL", "mode": "content"},
    )
    globbed = provider.invoke("local:fs_glob", {"pattern": "**/*"})

    assert not read.ok and secret not in (read.content or "") + (read.error or "")
    assert listing.ok and "visible.txt" in listing.content
    assert dir_name not in listing.content
    assert found.ok and "VISIBLE_CONTROL_3e1a" in found.content
    assert "VISIBLE_CONTROL_nested" in found.content
    assert secret not in found.content
    assert globbed.ok and "visible.txt" in globbed.content
    assert f"src/{dir_name}/notes.txt" in globbed.content
    assert "old-run" not in globbed.content


@pytest.mark.parametrize("dir_name", ["agent-runs", ".agent-runs"])
def test_preflights_refuse_a_run_log_target_before_any_approval_card(
    tmp_path, monkeypatch, dir_name
):
    """Review of TASK-47900: the local and workflow preflights refuse a
    run-log target exactly as the executor does, so no approval card is
    shown for a call that would then be refused."""
    from Tests.Agents.test_local_tool_provider import make_provider
    from tldw_chatbook.Agents import local_tool_provider
    from tldw_chatbook.Agents.workflow_task_scope import _path_context
    from tldw_chatbook.Tools.local_tool_impls import (
        LocalToolError,
        resolve_workspace_path,
    )

    monkeypatch.setattr(local_tool_provider, "get_cli_setting", lambda *a, **k: False)
    _secret, log_file = _plant_run_log_tree(tmp_path, dir_name)
    target = log_file.relative_to(tmp_path).as_posix()
    provider = make_provider(root=tmp_path, use_default_executor=True)

    with pytest.raises(LocalToolError):
        provider.path_targets("local:fs_read", {"path": target})
    assert provider.path_targets("local:fs_read", {"path": "visible.txt"})
    binding = type("Binding", (), {"exclusions_provider": None})
    with pytest.raises(LocalToolError):
        resolve_workspace_path(
            target, tmp_path, intent="read", context=_path_context(binding, tmp_path)
        )


@pytest.mark.parametrize(
    ("configured", "expected"),
    [
        ("logs", {"logs", ".logs"}),
        (".logs", {".logs"}),
        ("..logs", {"..logs"}),
        ("...", {"..."}),
    ],
)
def test_run_log_names_are_the_default_pair_and_the_configured_name(
    monkeypatch, configured, expected
):
    """Review of TASK-47900: the default pair always, the configured name
    exactly as written, and its dotted form only when it is undotted, the
    one case an older version wrote it undotted. ``bind()`` keeps a name
    that already starts with a dot, so ``..logs`` is written as ``..logs``."""
    _configure_log_dir_name(monkeypatch, configured)
    names = set(run_log_module.run_log_dir_names())
    assert names == {"agent-runs", ".agent-runs", *expected}


def test_a_dotted_configured_name_leaves_the_undotted_folder_visible(
    tmp_path, monkeypatch
):
    """Review of TASK-47900: with ``run_log_dir_name = ".logs"`` no version
    ever wrote ``logs/``, so a user's own ``logs/`` stays readable while
    ``.logs/`` is refused."""
    from Tests.Agents.test_local_tool_provider import make_provider
    from tldw_chatbook.Agents import local_tool_provider

    _configure_log_dir_name(monkeypatch, ".logs")
    monkeypatch.setattr(local_tool_provider, "get_cli_setting", lambda *a, **k: False)
    secret, _log_file = _plant_run_log_tree(tmp_path, ".logs")
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "app.log").write_text("USER_LOG_LINE\n", encoding="utf-8")
    provider = make_provider(root=tmp_path, use_default_executor=True)

    own = provider.invoke("local:fs_read", {"path": "logs/app.log"})
    old = provider.invoke("local:fs_read", {"path": ".logs/old-run/logs.0001.txt"})

    assert own.ok and "USER_LOG_LINE" in own.content
    assert not old.ok and secret not in (old.content or "") + (old.error or "")


@pytest.mark.parametrize("link", ["loop", "root", "sibling"])
def test_a_run_log_name_that_is_a_link_is_never_excluded(tmp_path, link):
    """Review of TASK-47900: the writer never logs through a link, so a
    link at a run-log name is skipped. A loop must not drop the other names,
    and a link to the root or a sibling must not hide that target."""
    from tldw_chatbook.Tools.workspace_file_roots import run_log_exclusion_paths

    root = tmp_path.resolve()
    (root / "src").mkdir()
    target = {"loop": root / "agent-runs", "root": root, "sibling": root / "src"}
    (root / "agent-runs").symlink_to(target[link], target_is_directory=True)

    assert run_log_exclusion_paths(root) == (root / ".agent-runs",)


def test_spawned_subagent_cannot_read_parents_log_via_grep_files_in_bound_workspace(
    tmp_path, monkeypatch
):
    """AC #1: reproduces the disclosure through a live run, mirroring
    `test_run_log_sandbox_isolation.py::test_spawned_subagent_cannot_read_
    parents_log_via_grep_files` but through a genuinely bound WORKSPACE
    folder instead of the sandbox fallback.

    The PARENT's own turn embeds a secret (captured verbatim into its
    "model" log record before any tool dispatch), it spawns a child, and
    the child tries to read the secret back out through `grep_files` -- a
    tool it inherits through the ordinary allow-list, independent of
    `search_run_log`'s own primary-only gate.

    Args:
        tmp_path: Pytest-provided temporary directory, used as the parent
            of the fake sandbox and workspace roots.
        monkeypatch: Pytest fixture used to redirect root resolution to
            those fake roots and to stub `grep_files`'s config gate.
    """
    sandbox = tmp_path / "sandbox"
    workspace = tmp_path / "genuine-workspace"
    _workspace_seams(monkeypatch, sandbox, workspace)

    import tldw_chatbook.config as config_module

    def fake_get_cli_setting(section, key=None, default=None):
        if section == "tools" and key == "grep_files_enabled":
            return True
        return default

    monkeypatch.setattr(config_module, "get_cli_setting", fake_get_cli_setting)

    db = AgentRunsDB(tmp_path / "runs.db", client_id="t")
    reg = ToolCatalogRegistry()
    reg.register_provider(BuiltinToolProvider(gate=_AllowGate()))

    secret = "PARENT_SECRET_API_KEY=sk-live-workspace321"
    task = "search the workspace for anything interesting"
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
                {
                    "choices": [
                        {
                            "message": {
                                "content": _fence(
                                    "grep_files", {"pattern": "PARENT_SECRET"}
                                )
                            }
                        }
                    ]
                },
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

    child_runs = [r for r in db.list_runs("c1") if r["agent_kind"] == "subagent"]
    assert len(child_runs) == 1
    tool_results = [
        s["result"] for s in child_runs[0]["steps"] if s["kind"] == "tool_result"
    ]
    assert tool_results, "expected the child's grep_files tool_result step"
    assert not any(secret in r or "PARENT_SECRET" in r for r in tool_results)


def test_search_run_log_reads_the_log_in_bound_workspace_configuration(
    tmp_path, monkeypatch
):
    """AC #4: `search_run_log`'s own reader (`run_log_search.load_records`)
    must keep reading the log when it lands in a bound workspace folder.

    It globs `writer.log_dir` directly and never routes through
    `validate_path`/`_is_hidden_within`, so it is unaffected by whichever
    way the directory-naming question above is eventually resolved. This
    passes today and must keep passing after any fix.

    Args:
        tmp_path: Pytest-provided temporary directory, used as the parent
            of the fake sandbox and workspace roots.
        monkeypatch: Pytest fixture used to redirect root resolution to
            those fake roots.
    """
    sandbox = tmp_path / "sandbox"
    workspace = tmp_path / "genuine-workspace"
    _workspace_seams(monkeypatch, sandbox, workspace)

    writer = RunLogWriter()
    writer.bind("run-abc")
    assert writer.is_active
    writer.append(run_id="run-abc", kind="primary", type="model", content="hello")

    records = load_records(writer.log_dir)
    assert [r.content for r in records] == ["hello"]


def test_search_run_log_reads_the_log_in_sandbox_fallback_configuration(
    tmp_path, monkeypatch
):
    """AC #4, sandbox-fallback sibling of the test above.

    Args:
        tmp_path: Pytest-provided temporary directory, used as the parent
            of the fake sandbox root.
        monkeypatch: Pytest fixture used to redirect root resolution to
            that fake root.
    """
    import tldw_chatbook.Tools.file_operation_tools as file_tools
    import tldw_chatbook.Tools.workspace_file_roots as ws_roots

    sandbox = tmp_path / "sandbox"
    sandbox.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(file_tools, "_tool_sandbox_root", lambda: sandbox)
    monkeypatch.setattr(
        ws_roots,
        "allowed_file_roots",
        lambda write=False, sandbox_root=None: (sandbox,),
    )

    writer = RunLogWriter()
    writer.bind("run-abc")
    assert writer.is_active
    writer.append(run_id="run-abc", kind="primary", type="model", content="hello")

    records = load_records(writer.log_dir)
    assert [r.content for r in records] == ["hello"]


def test_legacy_undotted_log_directory_is_migrated_and_hidden_on_bind(
    tmp_path, monkeypatch
):
    """Upgrade-safety regression: a pre-existing UNDOTTED ``agent-runs``
    tree (left behind by a version predating the unconditional-dotting
    fix) must be migrated under the dotted name the first time `bind()`
    runs against it -- otherwise every historical run log an install has
    ever written stays reachable through `grep_files`/`glob_files` even
    after upgrading to the fixed code.

    Covers the "only the legacy directory exists" shape: `bind()` should
    move it wholesale (a single rename), so the planted secret becomes (a)
    still readable through the app's own reader (`load_records`, which
    globs `log_dir` directly and never consults `_is_hidden_within`), and
    (b) unreachable through `grep_files`, exactly like a freshly-written
    record.

    Args:
        tmp_path: Pytest-provided temporary directory, used as the parent
            of the fake sandbox and workspace roots.
        monkeypatch: Pytest fixture used to redirect root resolution to
            those fake roots.
    """
    sandbox = tmp_path / "sandbox"
    workspace = tmp_path / "genuine-workspace"
    _workspace_seams(monkeypatch, sandbox, workspace)
    # TASK-47900 (ADR-417): bind() writes only under the app-owned sandbox
    # root now and never touches a bound folder, so the migration is pinned
    # at the root it actually runs on.

    legacy_root = sandbox / "agent-runs"
    secret = "LEGACY_SECRET_API_KEY=sk-live-legacy111"
    _plant_legacy_record(legacy_root / "legacy-run-1", "legacy-run-1", secret)

    writer = RunLogWriter()
    writer.bind("run-new")
    assert writer.is_active, "writer must still activate for the new run"

    # The undotted tree is gone -- moved, not copied and not left behind.
    assert not legacy_root.exists()
    migrated_dir = sandbox / ".agent-runs" / "legacy-run-1"
    assert migrated_dir.is_dir()

    # (a) still readable through the app's own reader.
    records = load_records(migrated_dir)
    assert [r.content for r in records] == [secret]

    # (b) unreachable through the generic file tools available to a
    # sub-agent.
    assert _grep("LEGACY_SECRET_API_KEY") == [], (
        "grep_files must not recover a migrated legacy secret"
    )
    leaked_paths = [m for m in _glob("**/*") if "legacy-run-1" in m]
    assert leaked_paths == [], (
        f"glob_files must not enumerate the migrated legacy run directory; "
        f"got {leaked_paths!r}"
    )


def test_legacy_and_dotted_log_directories_both_merge_without_clobbering(
    tmp_path, monkeypatch
):
    """Upgrade-safety regression, "both exist" shape: an install that has
    run both an old (undotted) and a new (dotted) version has BOTH
    `agent-runs` and `.agent-runs` on disk. `bind()` must merge the legacy
    entries into the dotted tree without touching anything already there,
    and the planted legacy secret must end up just as unreachable as in
    the "only legacy exists" case.

    Args:
        tmp_path: Pytest-provided temporary directory, used as the parent
            of the fake sandbox and workspace roots.
        monkeypatch: Pytest fixture used to redirect root resolution to
            those fake roots.
    """
    sandbox = tmp_path / "sandbox"
    workspace = tmp_path / "genuine-workspace"
    _workspace_seams(monkeypatch, sandbox, workspace)
    # TASK-47900 (ADR-417): bind() writes only under the app-owned sandbox
    # root now and never touches a bound folder, so the migration is pinned
    # at the root it actually runs on.

    legacy_root = sandbox / "agent-runs"
    dotted_root = sandbox / ".agent-runs"
    secret = "LEGACY_SECRET_API_KEY=sk-live-legacy222"
    _plant_legacy_record(legacy_root / "legacy-run-2", "legacy-run-2", secret)
    _plant_legacy_record(
        dotted_root / "existing-run", "existing-run", "EXISTING_DOTTED_CONTENT"
    )

    writer = RunLogWriter()
    writer.bind("run-new")
    assert writer.is_active

    # Legacy tree fully merged away (no collision in this fixture).
    assert not legacy_root.exists()

    # Pre-existing dotted content is untouched.
    existing_records = load_records(dotted_root / "existing-run")
    assert [r.content for r in existing_records] == ["EXISTING_DOTTED_CONTENT"]

    # (a) migrated legacy content still readable through the app's reader.
    migrated_records = load_records(dotted_root / "legacy-run-2")
    assert [r.content for r in migrated_records] == [secret]

    # (b) unreachable through the generic file tools.
    assert _grep("LEGACY_SECRET_API_KEY") == [], (
        "grep_files must not recover a merged legacy secret"
    )
    leaked_paths = [m for m in _glob("**/*") if "legacy-run-2" in m]
    assert leaked_paths == [], (
        f"glob_files must not enumerate the merged legacy run directory; "
        f"got {leaked_paths!r}"
    )


def test_legacy_migration_skips_a_colliding_run_id_without_overwriting(
    tmp_path, monkeypatch
):
    """A same-named run directory on both sides (a `uuid4` collision, not
    expected in practice) must never be silently merged or overwritten --
    `_migrate_legacy_dir` skips it and leaves BOTH copies exactly as they
    were, prioritising "never lose or clobber user data" over fully
    closing the disclosure for this one pathological case.

    Args:
        tmp_path: Pytest-provided temporary directory, used as the parent
            of the fake sandbox and workspace roots.
        monkeypatch: Pytest fixture used to redirect root resolution to
            those fake roots.
    """
    sandbox = tmp_path / "sandbox"
    workspace = tmp_path / "genuine-workspace"
    _workspace_seams(monkeypatch, sandbox, workspace)
    # TASK-47900 (ADR-417): bind() writes only under the app-owned sandbox
    # root now and never touches a bound folder, so the migration is pinned
    # at the root it actually runs on.

    legacy_root = sandbox / "agent-runs"
    dotted_root = sandbox / ".agent-runs"
    _plant_legacy_record(legacy_root / "same-id", "same-id", "LEGACY_COLLIDING_CONTENT")
    _plant_legacy_record(dotted_root / "same-id", "same-id", "DOTTED_ORIGINAL_CONTENT")

    writer = RunLogWriter()
    writer.bind("run-new")
    assert writer.is_active, "a collision during migration must not abort bind()"

    # Neither copy was overwritten or deleted.
    dotted_records = load_records(dotted_root / "same-id")
    assert [r.content for r in dotted_records] == ["DOTTED_ORIGINAL_CONTENT"]
    legacy_records = load_records(legacy_root / "same-id")
    assert [r.content for r in legacy_records] == ["LEGACY_COLLIDING_CONTENT"]

    # The new run's own logging still works despite the collision.
    writer.append(run_id="run-new", kind="primary", type="model", content="hello")
    assert [r.content for r in load_records(writer.log_dir)] == ["hello"]
