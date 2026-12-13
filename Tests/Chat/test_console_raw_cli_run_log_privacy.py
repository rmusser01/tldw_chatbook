"""Agent file tools cannot reach the Raw CLI's run logs (TASK-44940).

The Raw CLI writes every command's exact text and output under
``<user data>/.local-command-runs`` (ADR-094). Once that directory existed,
the agent-facing sensitive-path rule exempted it like any other existing
container in the user data directory. What kept agents out was incidental:
the sandboxed file tools refuse dotted path components, and a workspace
binding that contains the user data directory is refused. A tool whose root
allows dotted names (the ``fs_*`` family, ADR-300) or a sandbox root set inside
the directory read the logs.

Each test writes a real log through the Raw CLI controller at the production
root on a fresh private profile, then points one tool family at it from roots
at, above and inside the user data directory. Where the root leaves anything
else reachable, the same calls read a control file beside it, so a refusal is
the rule's and not a broken setup's.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from Tests.Chat.test_console_raw_cli_persistence import (
    _controller,
    _local_command_records,
    _Runtime,
    _stash,
)
from Tests.private_profile import private_profile_test
from tldw_chatbook.Backup_Recovery.profile_paths import LOCAL_COMMAND_RUN_LOG_CONTAINER
from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB

#: In the command's output, so it reaches the log's tool_result record.
OUTPUT_MARKER = "RAW-CLI-OUTPUT-44940"
#: In the command text (``_stash``), so it reaches the tool_call record.
COMMAND_MARKER = "secret-command"
CONTROL_MARKER = "CONTROL-FILE-44940"
#: Regexes for the two markers that do not contain them, so a search that
#: echoes its pattern ("no matches for ...") does not read as a leak.
OUTPUT_PATTERN = "RAW-CLI-OUTPUT-4494[0]"
CONTROL_PATTERN = "CONTROL-FILE-4494[0]"


def _write_raw_cli_log(tmp_path: Path) -> tuple[Path, Path]:
    """Run one Raw CLI command; return ``(user data dir, its run log file)``."""
    from tldw_chatbook.config import get_user_data_dir
    from tldw_chatbook.UI.Console_Modules.wiring import _raw_cli_run_log_root

    db = AgentRunsDB(tmp_path / "agent-runs.db")
    errors: list[str] = []
    controller, workers = _controller(
        tmp_path,
        _Runtime(tmp_path, record_output=f"[stdout]\n{OUTPUT_MARKER}\n"),
        agent_runs_db=lambda: db,
        run_log_access=_raw_cli_run_log_root,
        errors=errors,
    )
    assert controller.start_user_command(_stash())
    workers.pop()()
    assert errors == []

    data = get_user_data_dir()
    (run,) = db.list_runs("durable-conversation-1", agent_kind="local_command")
    log = data / LOCAL_COMMAND_RUN_LOG_CONTAINER / run["id"] / "logs.0001.txt"
    records = _local_command_records(log.parent)
    assert [record.content for record in records] == [
        f"printf {COMMAND_MARKER}",
        f"[stdout]\n{OUTPUT_MARKER}\n",
    ]
    control = data / "tool_sandbox" / "control" / "notes.txt"
    control.parent.mkdir(parents=True, exist_ok=True)
    control.write_text(f"{CONTROL_MARKER}\n", encoding="utf-8")
    return data, log


def _leaks(result: Any) -> bool:
    text = str(result)
    return OUTPUT_MARKER in text or COMMAND_MARKER in text


@pytest.mark.asyncio
@private_profile_test
async def test_a_configured_sandbox_root_cannot_reach_a_raw_cli_log(
    tmp_path: Path,
    request: pytest.FixtureRequest,
) -> None:
    """``[tools] file_sandbox_root`` at, above and inside the user data directory.

    At and above, the dotted ``.local-command-runs`` component already kept
    ``read_file``/``glob_files``/``grep_files`` out; ``list_directory`` with
    ``include_hidden`` walked into it and listed every run. Inside, nothing
    dotted is left to refuse and only the rule stands between the tools and
    the log.
    """
    from tldw_chatbook.config import save_setting_to_cli_config
    from tldw_chatbook.Tools import file_operation_tools as fot

    data, log = _write_raw_cli_log(tmp_path)
    original = log.read_bytes()
    run_id = log.parent.name
    cases = (
        ("at", data, log.relative_to(data), Path("tool_sandbox/control/notes.txt")),
        (
            "above",
            data.parent,
            log.relative_to(data.parent),
            Path(data.name, "tool_sandbox/control/notes.txt"),
        ),
        ("inside", log.parent, Path(log.name), None),
    )
    for label, root, log_path, control_path in cases:
        assert save_setting_to_cli_config("tools", "file_sandbox_root", str(root))
        assert fot._tool_sandbox_root() == root.resolve(), label

        for target in (str(log_path), str(log)):
            read = await fot.ReadFileTool().execute(file_path=target)
            assert "error" in read and not _leaks(read), (label, target, read)
        listing = await fot.ListDirectoryTool().execute(
            directory_path=".", include_hidden=True, recursive=True, max_depth=5
        )
        globbed = await fot.GlobFiles().execute(pattern="**/*")
        grepped = await fot.GrepFiles().execute(pattern=OUTPUT_PATTERN)
        for result in (listing, globbed, grepped):
            assert not _leaks(result), (label, result)
        written = await fot.WriteFileTool().execute(
            file_path=str(log_path), content="overwritten"
        )
        assert "error" in written, (label, written)
        assert log.read_bytes() == original, label

        if control_path is None:
            # The root itself is in the refused directory: nothing to list.
            assert "protected path" in listing["error"], (label, listing)
            continue
        # Run ids are the directory's file names; none may be listed.
        for result in (listing, globbed):
            assert run_id not in str(result), (label, result)
        # The control: these same calls reach an ordinary file under the root.
        control = await fot.ReadFileTool().execute(file_path=str(control_path))
        assert control.get("content") == f"{CONTROL_MARKER}\n", (label, control)
        assert "notes.txt" in str(listing), (label, listing)
        control_grep = await fot.GrepFiles().execute(pattern=CONTROL_PATTERN)
        assert CONTROL_MARKER in str(control_grep), (label, control_grep)


@pytest.mark.asyncio
@private_profile_test
def test_a_workspace_root_cannot_reach_a_raw_cli_log(
    tmp_path: Path,
    request: pytest.FixtureRequest,
) -> None:
    """The ``fs_*`` family, whose roots allow dotted names (ADR-300).

    Before TASK-44940 a workspace root at or above the user data directory
    read the log through ``fs_read``. The calls below are the operations the
    pinned worker runs; the Console's executor is checked for what it decides
    before starting that worker: it refuses a path target outright and hands
    every enumeration the directory as an excluded subtree.
    """
    from tldw_chatbook.Tools.local_tool_impls import (
        LocalToolError,
        glob_files,
        grep_files,
        list_directory,
        read_file,
        write_file,
    )
    from tldw_chatbook.Tools.workspace_tool_executor import (
        WorkspaceToolExecutionError,
        WorkspaceToolExecutor,
    )

    data, log = _write_raw_cli_log(tmp_path)
    original = log.read_bytes()
    run_id = log.parent.name
    container = log.parent.parent
    cases = (
        ("above", data.parent, Path(data.name)),
        ("at", data, Path(".")),
        ("container", container, None),
        ("inside", log.parent, None),
    )

    def attempt(call: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            return call(*args, **kwargs)
        except LocalToolError as error:
            return f"refused: {error}"

    for label, root, data_path in cases:
        log_path = log.relative_to(root).as_posix()

        read = attempt(read_file, log_path, workspace_root=root)
        assert "protected path" in str(read) and not _leaks(read), (label, read)
        written = attempt(write_file, log_path, "overwritten", workspace_root=root)
        assert "protected path" in str(written), (label, written)
        assert log.read_bytes() == original, label
        globbed = attempt(glob_files, "**/*", workspace_root=root)
        grepped = attempt(grep_files, OUTPUT_PATTERN, workspace_root=root)
        for result in (globbed, grepped):
            assert not _leaks(result) and run_id not in str(result), (label, result)

        executor = WorkspaceToolExecutor(root)
        for operation, arguments in (
            ("fs_read", {"path": log_path}),
            ("fs_write", {"path": log_path, "content": "overwritten"}),
        ):
            intent = "write" if operation == "fs_write" else "read"
            with pytest.raises(WorkspaceToolExecutionError, match="invalid_request"):
                executor._build_request(operation, arguments, intent=intent)

        if data_path is None:
            # The root itself is in the refused directory.
            assert "protected path" in str(globbed), (label, globbed)
            continue
        listing = list_directory(data_path.as_posix(), workspace_root=root)
        assert LOCAL_COMMAND_RUN_LOG_CONTAINER not in listing, (label, listing)
        excluded = executor._build_request(
            "fs_glob", {"pattern": "**/*"}, intent="read"
        )
        assert {
            "kind": "subtree",
            "value": container.relative_to(root).as_posix(),
        } in excluded.arguments["sensitive_exclusions"], (label, excluded.arguments)
        # The control: the same root lists, reads and searches an ordinary file,
        # and the executor admits reading it.
        assert "tool_sandbox/" in listing, (label, listing)
        control_path = (data_path / "tool_sandbox/control/notes.txt").as_posix()
        control = read_file(control_path, workspace_root=root)
        assert CONTROL_MARKER in control, (label, control)
        executor._build_request("fs_read", {"path": control_path}, intent="read")
        assert CONTROL_MARKER in grep_files(CONTROL_PATTERN, workspace_root=root), label
