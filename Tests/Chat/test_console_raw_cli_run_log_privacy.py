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

from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncIterator, Iterator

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
    read the log through ``fs_read``. The Console runs these tools in a pinned
    worker: its executor refuses a path target before starting one and
    serializes the deny list for enumerations, which the worker's own
    ``_glob_relative_files``/``_grep_relative_files``/``_list_relative_directory``
    apply. Both halves run here, the worker's fed the executor's exclusions.
    The worker process itself is not started: a ``python -I`` child imports
    the package from the shared venv's editable install, not this checkout.
    """
    from tldw_chatbook.Tools.local_tool_impls import (
        MAX_GLOB_RESULTS,
        MAX_GREP_RESULTS,
        MAX_LIST_ENTRIES,
        LocalToolError,
        _glob_relative_files,
        _grep_relative_files,
        _list_relative_directory,
        glob_files,
        grep_files,
        list_directory,
        read_file,
        write_file,
    )
    from tldw_chatbook.Utils.sensitive_paths import SensitiveExclusion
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
            # The root itself is in the refused directory: no worker starts.
            assert "protected path" in str(globbed), (label, globbed)
            with pytest.raises(WorkspaceToolExecutionError, match="invalid_request"):
                executor._build_request("fs_glob", {"pattern": "**/*"}, intent="read")
            continue
        listing = list_directory(data_path.as_posix(), workspace_root=root)
        assert LOCAL_COMMAND_RUN_LOG_CONTAINER not in listing, (label, listing)

        # The pinned worker's own enumerators, fed exactly the exclusions the
        # executor serializes into its request (`workspace_tool_dispatch`).
        def worker_exclusions(
            operation: str, arguments: dict, field: str, executor=executor
        ) -> tuple:
            built = executor._build_request(operation, arguments, intent="read")
            return tuple(
                SensitiveExclusion(item["kind"], item["value"])
                for item in built.arguments[field]
            )

        subtree = SensitiveExclusion("subtree", container.relative_to(root).as_posix())
        glob_exclusions = worker_exclusions(
            "fs_glob", {"pattern": "**/*"}, "sensitive_exclusions"
        )
        assert subtree in glob_exclusions, (label, glob_exclusions)
        worker_glob = _glob_relative_files(
            "**/*",
            workspace=root,
            max_results=MAX_GLOB_RESULTS,
            sensitive_exclusions=glob_exclusions,
            validate_targets=True,
        )
        worker_grep = _grep_relative_files(
            OUTPUT_PATTERN,
            workspace=root,
            mode="content",
            max_results=MAX_GREP_RESULTS,
            sensitive_exclusions=worker_exclusions(
                "fs_grep", {"pattern": OUTPUT_PATTERN}, "content_exclusions"
            ),
        )
        worker_list = _list_relative_directory(
            data_path,
            workspace=root,
            max_entries=MAX_LIST_ENTRIES,
            sensitive_exclusions=worker_exclusions(
                "fs_list", {"path": data_path.as_posix()}, "sensitive_exclusions"
            ),
        )
        for result in (worker_glob, worker_grep, worker_list):
            assert not _leaks(result) and run_id not in result, (label, result)
        assert LOCAL_COMMAND_RUN_LOG_CONTAINER not in worker_list, (label, worker_list)

        # The control: the same root lists, reads and searches an ordinary file,
        # in-process and in the worker's enumerators, and the executor admits
        # reading it.
        assert "tool_sandbox/" in listing, (label, listing)
        assert "tool_sandbox/" in worker_list, (label, worker_list)
        assert "notes.txt" in worker_glob, (label, worker_glob)
        control_path = (data_path / "tool_sandbox/control/notes.txt").as_posix()
        control = read_file(control_path, workspace_root=root)
        assert CONTROL_MARKER in control, (label, control)
        executor._build_request("fs_read", {"path": control_path}, intent="read")
        assert CONTROL_MARKER in grep_files(CONTROL_PATTERN, workspace_root=root), label
        control_grep = _grep_relative_files(
            CONTROL_PATTERN,
            workspace=root,
            mode="content",
            max_results=MAX_GREP_RESULTS,
            sensitive_exclusions=worker_exclusions(
                "fs_grep", {"pattern": CONTROL_PATTERN}, "content_exclusions"
            ),
        )
        assert CONTROL_MARKER in control_grep, (label, control_grep)


@asynccontextmanager
async def _native_custody_host(tmp_path: Path) -> AsyncIterator[SimpleNamespace]:
    """A Console Raw CLI controller whose calls the native custody owns.

    As production wires it: the custody, not ``run_log_access``, supplies the
    log root, and a real shell runs the command.
    """
    from Tests.console_provider_doubles import persisted_console_store
    from tldw_chatbook.Chat.console_raw_cli import RawCliRuntime
    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
    from tldw_chatbook.UI.Console_Modules.raw_cli import ConsoleRawCliController

    store = persisted_console_store(db_path=tmp_path / "chat.db")
    session = store.create_session()
    raw = RawCliRuntime(read_permitted=lambda: True)
    assert raw.arm().armed
    app = SimpleNamespace(
        app_config={},
        chachanotes_db=store.persistence.db,
        raw_cli_runtime=raw,
        workspace_registry_service=None,
    )
    runtime = app.console_runtime = ConsoleRuntime(app)
    runtime.set_chat_store(store)
    runtime.ensure_activity_receipt_service()
    workers: list[Any] = []
    errors: list[Any] = []
    controller = ConsoleRawCliController(
        raw_cli_runtime=lambda: raw,
        native_source=runtime.raw_cli_source,
        active_session_id=lambda: session.id,
        persist_session_if_needed=store.persist_session_if_needed,
        active_leaf_anchor=store.active_leaf,
        persisted_leaf_anchor=store.persisted_message_id_for_session_node,
        selected_local_root=lambda _sid: None,
        private_scratch_root=lambda sid: runtime.scratch_spaces.snapshot(sid).root,
        refusal_stash_bank=runtime.raw_cli_refusal_stash_bank,
        accepts_raw_cli_refusal_callbacks=lambda: (
            runtime.accepts_raw_cli_refusal_callbacks
        ),
        restore_stash=lambda sid, stash: True,
        append_local_error=lambda sid, text: errors.append(text),
        append_store_marker=store.append_message,
        update_store_marker=store.update_tool_marker,
        agent_runs_db=lambda: runtime._agent_runs_db,
        # Unused while the native custody owns the call.
        run_log_access=lambda: tmp_path / "unused",
        start_worker=lambda work, **kwargs: workers.append(work),
        marshal_to_ui=lambda callback, *args: callback(*args),
    )
    try:
        yield SimpleNamespace(
            controller=controller,
            runtime=runtime,
            session=session,
            workers=workers,
            errors=errors,
        )
    finally:
        raw.shutdown()
        await runtime.dispose()
        store.persistence.db.close_connection()


def _raw_stash() -> Any:
    from tldw_chatbook.Widgets.Console.console_composer_bar import ConsoleDraftStash

    return ConsoleDraftStash(
        segments=[],
        text=f"! printf {OUTPUT_MARKER}",
        has_paste=False,
        raw_cli_prefix_typed=True,
    )


@pytest.mark.asyncio
@private_profile_test
async def test_the_native_custody_logs_where_the_rule_protects(
    tmp_path: Path,
    request: pytest.FixtureRequest,
) -> None:
    """Production roots the log at the Raw CLI custody's ``log_root``.

    The custody observes it lexically from the config cache, and from ``{}``
    when that cache is cold, as a config write leaves it until it is
    republished. With a custom profile name that is the default profile's
    directory, which no rule protects; once the cache reloaded during the
    call, the custody's selection check refused the command. The custody now
    warms the cache first, and the worker checks the root against the
    accessor the rule protects before creating anything.
    """
    import asyncio
    import stat

    from tldw_chatbook import config
    from tldw_chatbook.Backup_Recovery import profile_paths
    from tldw_chatbook.Utils.sensitive_paths import is_sensitive_path

    assert config.save_setting_to_cli_config("general", "users_name", "custody_44940")
    data = config.get_user_data_dir()
    default = profile_paths.user_data_dir({})
    assert data.name == "custody_44940" and default != data

    async with _native_custody_host(tmp_path) as host:
        config._invalidate_config_caches()
        assert host.controller.start_user_command(_raw_stash())
        await asyncio.to_thread(host.workers.pop())

    assert host.errors == []
    (run,) = host.runtime._agent_runs_db.list_runs(
        host.session.persisted_conversation_id
    )
    assert run["status"] == "done"
    log = data / LOCAL_COMMAND_RUN_LOG_CONTAINER / run["id"] / "logs.0001.txt"
    assert OUTPUT_MARKER in log.read_text("utf-8")
    assert stat.S_IMODE(log.stat().st_mode) == 0o600
    assert is_sensitive_path(log)
    elsewhere = default / LOCAL_COMMAND_RUN_LOG_CONTAINER
    assert not (elsewhere.exists() or elsewhere.is_symlink())


@contextmanager
def _config_write_in_progress(*, cold: bool, seconds: float) -> Iterator[None]:
    """Hold the config locks from another thread as a whole-file write does.

    A write takes the settings rebuild lock, then the config-file lock, and
    from ``_commit_serialized_cli_config_unlocked``'s cache invalidation to
    its republish the config cache is cold (``cold=True``). Here the next
    read after the locks are released reloads the same file instead.
    """
    import threading

    from tldw_chatbook import config

    held, release = threading.Event(), threading.Event()

    def write() -> None:
        with config._settings_rebuild_lock(), config._config_file_lock():
            if cold:
                config._invalidate_config_caches()
            held.set()
            release.wait(seconds)

    writer = threading.Thread(target=write)
    writer.start()
    try:
        assert held.wait(5)
        yield
    finally:
        release.set()
        writer.join(5)


@pytest.mark.asyncio
@private_profile_test
async def test_a_raw_cli_capture_never_waits_on_a_config_write_with_a_warm_cache(
    tmp_path: Path,
    request: pytest.FixtureRequest,
) -> None:
    """``start_user_command`` runs on the UI thread. With the config cache warm,
    as in a running app, the custody it builds there takes no config lock, so
    a write in progress on another thread does not hold the UI thread up."""
    import asyncio
    import time

    from tldw_chatbook import config

    hold_seconds = 2.0
    async with _native_custody_host(tmp_path) as host:
        config.load_cli_config_and_ensure_existence()
        with _config_write_in_progress(cold=False, seconds=hold_seconds):
            started = time.monotonic()
            assert host.controller.start_user_command(_raw_stash())
            elapsed = time.monotonic() - started
        assert elapsed < hold_seconds / 2, f"the UI thread waited {elapsed:.2f}s"
        await asyncio.to_thread(host.workers.pop())

    assert host.errors == []
    (run,) = host.runtime._agent_runs_db.list_runs(
        host.session.persisted_conversation_id
    )
    log = config.get_local_command_run_log_dir() / run["id"] / "logs.0001.txt"
    assert OUTPUT_MARKER in log.read_text("utf-8")


@pytest.mark.asyncio
@private_profile_test
async def test_a_capture_in_a_config_writes_cold_window_keeps_a_custom_profile(
    tmp_path: Path,
    request: pytest.FixtureRequest,
) -> None:
    """In a write's cold window the capture waits for the write (its
    execution-capacity read already did). It must then observe the custom
    profile, not ``{}``'s default one, or the custody's own selection check
    refuses the command once the write republishes."""
    import asyncio
    import stat

    from tldw_chatbook import config

    assert config.save_setting_to_cli_config("general", "users_name", "window_44940")
    data = config.get_user_data_dir()
    assert data.name == "window_44940"
    async with _native_custody_host(tmp_path) as host:
        config.load_cli_config_and_ensure_existence()
        with _config_write_in_progress(cold=True, seconds=1.0):
            assert host.controller.start_user_command(_raw_stash())
        await asyncio.to_thread(host.workers.pop())

    assert host.errors == []
    (run,) = host.runtime._agent_runs_db.list_runs(
        host.session.persisted_conversation_id
    )
    log = data / LOCAL_COMMAND_RUN_LOG_CONTAINER / run["id"] / "logs.0001.txt"
    assert OUTPUT_MARKER in log.read_text("utf-8")
    assert stat.S_IMODE(log.stat().st_mode) == 0o600
