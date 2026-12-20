import copy
import dataclasses
import json
import logging
import os
import shutil
import subprocess
import unicodedata
from collections import UserDict
from io import BytesIO
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

import tldw_chatbook.Agents.local_tool_provider as local_tool_provider
from tldw_chatbook.Agents.local_tool_provider import (
    LOCAL_AUTHORITY_UNAVAILABLE_REFUSAL,
    LOCAL_DENY_REFUSAL,
    LOCAL_GATE_ERROR_REFUSAL,
    LOCAL_KILL_SWITCH_REFUSAL,
    LOCAL_ROOT_CHANGED_REFUSAL,
    LOCAL_TIMEOUT_REFUSAL,
    LOCAL_USER_DENY_REFUSAL,
    LOCAL_WORKER_FAILED_REFUSAL,
    TODO_UPDATE_DELETE_RULE,
    LocalApprovalEffect,
    LocalToolExposure,
    LocalToolProvider,
    LocalToolSpec,
    RunAdmittedWorkspaceRoot,
)
from tldw_chatbook.Agents.run_context import use_run_id
from tldw_chatbook.Agents.session_todo_store import (
    MAX_TODO_CONTENT_CHARS,
    MAX_TODO_ITEMS,
    MAX_TODO_NUMBER,
    TODO_STATUSES,
    SessionTodoStore,
)
from tldw_chatbook.Agents.tool_catalog import ToolExecutionPolicy
from tldw_chatbook.MCP.permission_store import EffectiveToolState, definition_hash
from tldw_chatbook.Tools import (
    git_tool_impls,
    local_tool_impls,
    patch_tool_impls,
    web_tool_impls,
)
from tldw_chatbook.Tools.watchlists_tool_service import WatchlistsToolService
from tldw_chatbook.Tools.workspace_tool_executor import (
    WorkspaceToolExecutionError,
    WorkspaceToolExecutor,
)
from tldw_chatbook.Tools.workspace_tool_protocol import WorkspaceToolResponse
from Tests.workspace_worker_test_support import run_in_process_workspace_worker
from Tests.Chat.console_controller_factory import bind_app

# Default specs read the real config source admitted during collection.
pytestmark = pytest.mark.bootstrap_profile

ALLOW = EffectiveToolState(state="allow", origin="tool_override")
ASK = EffectiveToolState(state="ask", origin="global_default")
DENY = EffectiveToolState(state="deny", origin="tool_override")

#: PR2a Task 5: per-turn stamps are keyed by RUN. Every test here drives a
#: single run, so it stamps and dispatches under this one id.
RUN = "run-1"


class RecordingWorkspaceExecutor:
    """Record the public executor contract without launching a helper."""

    def __init__(
        self,
        result: str = "leased-result",
        error: str | None = None,
        error_message: str | None = None,
    ) -> None:
        self.result = result
        self.error = error
        self.error_message = error_message
        self.calls: list[tuple[str, dict, str]] = []

    def execute(self, operation: str, arguments: dict, *, intent: str) -> str:
        self.calls.append((operation, dict(arguments), intent))
        if self.error is not None:
            raise WorkspaceToolExecutionError(self.error, self.error_message)
        return self.result


class InProcessWorkspaceExecutor:
    """Run the real validated worker dispatch without subprocess containment.

    Production routing is covered with fail-fast recording fakes above. Legacy
    behavior tests use this explicit test-only seam because isolated helpers
    cannot import an editable checkout from this linked worktree.
    """

    def __init__(self, workspace_root: Path) -> None:
        self._executor = WorkspaceToolExecutor(workspace_root)

    def execute(self, operation: str, arguments: dict, *, intent: str) -> str:
        request = self._executor._build_request(operation, arguments, intent=intent)
        stdout = BytesIO()
        run_in_process_workspace_worker(BytesIO(request.to_bytes()), stdout, BytesIO())
        frames = stdout.getvalue().splitlines()
        response = WorkspaceToolResponse.from_bytes(
            frames[-1], expected_operation_id=request.operation_id
        )
        if response.outcome != "success":
            raise WorkspaceToolExecutionError(response.code, response.error)
        return response.result or ""


@pytest.fixture(autouse=True)
def _dispatching_run():
    """Bind ``RUN`` as the dispatching run for every test in this module.

    ``invoke()`` reads the run whose call it is executing from
    ``run_context`` (bound in production by ``AgentService`` around each
    invocation), so a test that stamps for ``RUN`` and then invokes must
    be running as ``RUN`` -- exactly as production does.
    """
    with use_run_id(RUN):
        yield


@pytest.fixture(autouse=True)
def _reset_web_tool_state():
    """task-2832: web_search gained a module-level result cache, so any
    test file invoking web tools through the provider must reset module
    state or a cached "python" search from one test leaks into the next
    (5 tests here failed exactly that way when the cache landed). Any
    NEW test file that invokes web tools through the provider needs the
    same reset (or move this to a Tests/Agents/conftest.py autouse)."""
    web_tool_impls._reset_state_for_tests()
    yield
    web_tool_impls._reset_state_for_tests()


def make_provider(state=ALLOW, kill=False, **kwargs):
    use_default_executor = kwargs.pop("use_default_executor", False)
    kwargs.setdefault("resolve_state", lambda hub: state)
    kwargs.setdefault("kill_switch", lambda: kill)
    root = Path(kwargs.pop("root", ".")).resolve() if "root" in kwargs else Path(".")
    if not use_default_executor:
        kwargs.setdefault("workspace_executor", InProcessWorkspaceExecutor(root))
    return LocalToolProvider(
        workspace_root=root,
        **kwargs,
    )


def admitted_root(
    *,
    alias: str,
    root: Path,
    allow_write: bool,
    executor: RecordingWorkspaceExecutor | None,
    guard=lambda _write: True,
) -> RunAdmittedWorkspaceRoot:
    """Build one opaque run authority without registry or path leakage."""
    return RunAdmittedWorkspaceRoot(
        workspace_id="workspace-1",
        binding_id=alias,
        alias=alias,
        root=root,
        locator_fingerprint=f"fingerprint-{alias}",
        root_identity=((str(root), 1, 2, 0o40755),),
        allow_write=allow_write,
        guard=guard,
        workspace_executor=executor,
    )


def test_empty_admitted_roots_remove_only_path_tools(tmp_path):
    provider = make_provider(
        root=tmp_path,
        admitted_roots=(),
        todo_store=SessionTodoStore(),
    )
    names = {entry.name for entry in provider.list_catalog()}

    assert local_tool_provider._PATH_AUTHORITY_LOCAL_NAMES.isdisjoint(names)
    assert {"web_fetch", "web_search", "todo_create", "todo_list"} <= names


def test_one_admitted_root_adds_optional_stable_alias_and_routes_without_it(
    tmp_path,
):
    executor = RecordingWorkspaceExecutor()
    root = admitted_root(
        alias="folder-stable-a",
        root=tmp_path,
        allow_write=True,
        executor=executor,
    )
    provider = make_provider(root=tmp_path, admitted_roots=(root,))

    schema = provider.load_schema("local:fs_read").parameters
    assert schema["properties"]["root_alias"]["enum"] == ["folder-stable-a"]
    assert "root_alias" not in schema["required"]

    result = provider.invoke("local:fs_read", {"path": "a.txt"})

    assert result.ok
    assert executor.calls == [("fs_read", {"path": "a.txt"}, "read")]


def test_root_alias_schema_changes_permission_definition_hash(tmp_path):
    legacy = make_provider(root=tmp_path)
    admitted = make_provider(
        root=tmp_path,
        admitted_roots=(
            admitted_root(
                alias="folder-stable-a",
                root=tmp_path,
                allow_write=False,
                executor=RecordingWorkspaceExecutor(),
            ),
        ),
    )
    legacy_tool = legacy.hub_tool_for("fs_read")
    admitted_tool = admitted.hub_tool_for("fs_read")

    assert definition_hash(
        legacy_tool.description, legacy_tool.input_schema
    ) != definition_hash(admitted_tool.description, admitted_tool.input_schema)


def test_multiple_admitted_roots_require_alias_and_route_exactly_once(tmp_path):
    first_executor = RecordingWorkspaceExecutor(result="first")
    second_executor = RecordingWorkspaceExecutor(result="second")
    roots = (
        admitted_root(
            alias="folder-stable-b",
            root=tmp_path / "b",
            allow_write=True,
            executor=second_executor,
        ),
        admitted_root(
            alias="folder-stable-a",
            root=tmp_path / "a",
            allow_write=False,
            executor=first_executor,
        ),
    )
    provider = make_provider(root=tmp_path, admitted_roots=roots)

    schema = provider.load_schema("local:fs_read").parameters
    assert schema["properties"]["root_alias"]["enum"] == [
        "folder-stable-a",
        "folder-stable-b",
    ]
    assert "root_alias" in schema["required"]
    missing = provider.invoke("local:fs_read", {"path": "a.txt"})
    selected = provider.invoke(
        "local:fs_read",
        {"root_alias": "folder-stable-b", "path": "a.txt"},
    )

    assert not missing.ok and "root_alias" in missing.error
    assert selected.ok and selected.content == "second"
    assert first_executor.calls == []
    assert second_executor.calls == [("fs_read", {"path": "a.txt"}, "read")]


def test_mixed_access_roots_refuse_mutation_on_read_only_alias(tmp_path):
    read_executor = RecordingWorkspaceExecutor()
    write_executor = RecordingWorkspaceExecutor()
    provider = make_provider(
        root=tmp_path,
        admitted_roots=(
            admitted_root(
                alias="folder-ro",
                root=tmp_path / "ro",
                allow_write=False,
                executor=read_executor,
            ),
            admitted_root(
                alias="folder-rw",
                root=tmp_path / "rw",
                allow_write=True,
                executor=write_executor,
            ),
        ),
    )

    refused = provider.invoke(
        "local:fs_write",
        {"root_alias": "folder-ro", "path": "a.txt", "content": "x"},
    )
    allowed = provider.invoke(
        "local:fs_write",
        {"root_alias": "folder-rw", "path": "a.txt", "content": "x"},
    )

    assert not refused.ok and refused.outcome == "blocked"
    assert read_executor.calls == []
    assert allowed.ok
    assert write_executor.calls == [
        ("fs_write", {"path": "a.txt", "content": "x"}, "write")
    ]


def test_fs_mkdir_creates_a_directory_through_an_admitted_rw_root(tmp_path):
    """TASK-35081: the incident's "create a folder" ask, end to end."""
    root = admitted_root(
        alias="folder-rw",
        root=tmp_path,
        allow_write=True,
        executor=InProcessWorkspaceExecutor(tmp_path),
    )
    provider = make_provider(root=tmp_path, admitted_roots=(root,))

    created = provider.invoke("local:fs_mkdir", {"path": "reports/2026"})
    retried = provider.invoke("local:fs_mkdir", {"path": "reports/2026"})

    assert created.ok and "created directory" in created.content
    assert retried.ok and "already exists" in retried.content
    assert (tmp_path / "reports" / "2026").is_dir()


def test_fs_mkdir_is_stripped_when_no_root_is_writable(tmp_path):
    provider = make_provider(
        root=tmp_path,
        admitted_roots=(
            admitted_root(
                alias="folder-ro",
                root=tmp_path,
                allow_write=False,
                executor=RecordingWorkspaceExecutor(),
            ),
        ),
    )
    names = {entry.name for entry in provider.list_catalog()}

    assert "fs_mkdir" not in names
    assert "fs_write" not in names
    assert "fs_read" in names


def test_fs_mkdir_refused_on_read_only_alias_mixed_roots(tmp_path):
    read_executor = RecordingWorkspaceExecutor()
    provider = make_provider(
        root=tmp_path,
        admitted_roots=(
            admitted_root(
                alias="folder-ro",
                root=tmp_path / "ro",
                allow_write=False,
                executor=read_executor,
            ),
            admitted_root(
                alias="folder-rw",
                root=tmp_path / "rw",
                allow_write=True,
                executor=RecordingWorkspaceExecutor(),
            ),
        ),
    )

    refused = provider.invoke(
        "local:fs_mkdir", {"root_alias": "folder-ro", "path": "new"}
    )

    assert not refused.ok and refused.outcome == "blocked"
    assert read_executor.calls == []


def test_fs_mkdir_preflight_maps_directory_target_and_consults_the_chain_guard(
    tmp_path, monkeypatch
):
    """TASK-35081 review follow-up: the preflight never promises a target
    the executor would refuse, and classifies the target as a directory.

    The chain guard itself is denylist-driven and environment-dependent;
    this test pins the preflight's WIRING — the guard is consulted and a
    refusal surfaces as a model-actionable LocalToolError — by
    monkeypatching the guard predicate (the provider imports it
    function-locally, so patching the defining module takes effect).
    """
    import tldw_chatbook.Utils.sensitive_paths as sensitive_paths_module
    from tldw_chatbook.Tools.local_tool_impls import LocalToolError

    provider = make_provider(
        root=tmp_path,
        admitted_roots=(
            admitted_root(
                alias="folder-rw",
                root=tmp_path,
                allow_write=True,
                executor=RecordingWorkspaceExecutor(),
            ),
        ),
    )

    targets = provider.path_targets("local:fs_mkdir", {"path": "a/b"})

    assert [(target.path, target.kind) for target in targets] == [
        (tmp_path.resolve() / "a" / "b", "directory")
    ]

    monkeypatch.setattr(
        sensitive_paths_module, "refuses_new_directory_chain", lambda *a, **k: True
    )
    # The raw-arg form ("creating 'c/d'") is unique to the provider's
    # branch; the resolve choke point's write-chain refusal echoes the
    # ABSOLUTE path, so this match pins which raise fired (review Minor
    # on #3154: a future function-local import in local_tool_impls must
    # not silently shift the exercised path).
    with pytest.raises(LocalToolError, match=r"creating 'c/d' would collide"):
        provider.path_targets("local:fs_mkdir", {"path": "c/d"})


def test_admitted_root_guard_revokes_before_executor(tmp_path):
    executor = RecordingWorkspaceExecutor()
    provider = make_provider(
        root=tmp_path,
        admitted_roots=(
            admitted_root(
                alias="folder-revoked",
                root=tmp_path,
                allow_write=True,
                executor=executor,
                guard=lambda _write: False,
            ),
        ),
    )

    result = provider.invoke("local:fs_read", {"path": "a.txt"})

    assert not result.ok and result.outcome == "blocked"
    assert result.error == LOCAL_ROOT_CHANGED_REFUSAL
    assert executor.calls == []


def test_unusable_admitted_root_is_omitted_without_losing_other_tools(
    tmp_path, monkeypatch
):
    bad_root = tmp_path / "removed"
    good_root = tmp_path / "good"
    good_executor = RecordingWorkspaceExecutor(result="good")

    class FailingExecutor:
        def __init__(self, root: Path) -> None:
            assert Path(root) == bad_root
            raise OSError("root disappeared")

    monkeypatch.setattr(local_tool_provider, "WorkspaceToolExecutor", FailingExecutor)
    provider = make_provider(
        root=tmp_path,
        admitted_roots=(
            admitted_root(
                alias="bad",
                root=bad_root,
                allow_write=True,
                executor=None,
            ),
            admitted_root(
                alias="good",
                root=good_root,
                allow_write=True,
                executor=good_executor,
            ),
        ),
    )

    names = {entry.name for entry in provider.list_catalog()}
    schema = provider.load_schema("local:fs_read").parameters
    bad = provider.invoke("local:fs_read", {"root_alias": "bad", "path": "a.txt"})
    good = provider.invoke("local:fs_read", {"root_alias": "good", "path": "a.txt"})

    assert "web_fetch" in names
    assert schema["properties"]["root_alias"]["enum"] == ["good"]
    assert not bad.ok and "root_alias" in bad.error
    assert good.ok and good.content == "good"


def test_custom_path_specs_are_rejected_with_admitted_roots(tmp_path):
    custom_path_spec = LocalToolSpec(
        name="fs_read",
        description="custom read",
        parameters={"type": "object", "properties": {}},
        handler=lambda _args: "custom",
        exposure=LocalToolExposure.CONSOLE_ONLY,
        approval_effects=(LocalApprovalEffect.PRIVATE_READ,),
    )
    root = admitted_root(
        alias="folder-a",
        root=tmp_path,
        allow_write=False,
        executor=RecordingWorkspaceExecutor(),
    )

    with pytest.raises(ValueError, match="custom path specs"):
        make_provider(root=tmp_path, specs=[custom_path_spec], admitted_roots=(root,))


def test_custom_non_path_specs_remain_usable_with_admitted_roots(tmp_path):
    custom_spec = LocalToolSpec(
        name="custom_status",
        description="custom status",
        parameters={"type": "object", "properties": {}},
        handler=lambda _args: "custom",
        exposure=LocalToolExposure.CONSOLE_ONLY,
        approval_effects=(),
    )
    root = admitted_root(
        alias="folder-a",
        root=tmp_path,
        allow_write=False,
        executor=RecordingWorkspaceExecutor(),
    )
    provider = make_provider(root=tmp_path, specs=[custom_spec], admitted_roots=(root,))

    result = provider.invoke("local:custom_status", {})

    assert result.ok and result.content == "custom"


@pytest.mark.parametrize(
    "outcome",
    [
        "success",
        "domain_error",
        "unexpected_error",
    ],
)
def test_admitted_root_locator_is_redacted_from_local_results(tmp_path, outcome):
    private_root = tmp_path / "private-binding"
    if outcome == "success":
        executor = RecordingWorkspaceExecutor(result=f"{private_root}/result.txt")
    elif outcome == "domain_error":
        executor = RecordingWorkspaceExecutor(
            error="tool_failure", error_message=f"failed at {private_root}/result.txt"
        )
    else:

        class UnexpectedFailureExecutor(RecordingWorkspaceExecutor):
            def execute(self, operation: str, arguments: dict, *, intent: str) -> str:
                raise RuntimeError(f"failed at {private_root}/result.txt")

        executor = UnexpectedFailureExecutor()
    root = admitted_root(
        alias="folder-a",
        root=private_root,
        allow_write=False,
        executor=executor,
    )
    provider = make_provider(root=tmp_path, admitted_roots=(root,))

    result = provider.invoke("local:fs_read", {"path": "result.txt"})
    rendered = result.content if result.ok else result.error

    assert str(private_root) not in rendered
    assert "result.txt" in rendered


_LOCAL_WORKSPACE_EXECUTOR_CASES = (
    ("fs_list", {"path": "docs"}, "read"),
    ("fs_read", {"path": "a.txt", "offset": 2, "limit": 4}, "read"),
    ("fs_write", {"path": "a.txt", "content": "new"}, "write"),
    (
        "fs_edit",
        {
            "path": "a.txt",
            "old_string": "old",
            "new_string": "new",
            "replace_all": True,
        },
        "write",
    ),
    ("fs_patch", {"diff": "bounded patch", "dry_run": True}, "write"),
    ("fs_glob", {"pattern": "**/*.py", "max_results": 7}, "read"),
    (
        "fs_grep",
        {"pattern": "needle", "mode": "files", "max_results": 8},
        "read",
    ),
    ("git_status", {"path": "src"}, "read"),
    (
        "git_diff",
        {
            "staged": True,
            "commit_range": "HEAD~1..HEAD",
            "path": "a.py",
            "stat": True,
        },
        "read",
    ),
    ("git_log", {"count": 7, "path": "src"}, "read"),
    (
        "git_blame",
        {"path": "a.py", "start_line": 2, "end_line": 5},
        "read",
    ),
    ("git_branches", {}, "read"),
)


@pytest.mark.parametrize(
    ("tool_name", "arguments", "intent"),
    _LOCAL_WORKSPACE_EXECUTOR_CASES,
)
def test_each_local_workspace_tool_routes_once_through_injected_executor(
    tmp_path, monkeypatch, tool_name, arguments, intent
):
    """Deleting one leased handler must expose the corresponding direct core."""

    def direct_core_reached(*_args, **_kwargs):
        pytest.fail("production local tools must not call direct workspace cores")

    for module, names in (
        (
            local_tool_impls,
            (
                "list_directory",
                "read_file",
                "write_file",
                "edit_file",
                "glob_files",
                "grep_files",
            ),
        ),
        (patch_tool_impls, ("patch_files",)),
        (
            git_tool_impls,
            ("git_status", "git_diff", "git_log", "git_blame", "git_branches"),
        ),
    ):
        for name in names:
            monkeypatch.setattr(module, name, direct_core_reached)

    executor = RecordingWorkspaceExecutor()
    provider = make_provider(root=tmp_path, workspace_executor=executor)

    result = provider.invoke(f"local:{tool_name}", arguments)

    assert result.ok and result.content == "leased-result"
    assert executor.calls == [(tool_name, arguments, intent)]


def test_local_provider_constructs_and_uses_real_executor_when_omitted(
    tmp_path, monkeypatch
):
    constructed: list[Path] = []

    class RecordingFactory(RecordingWorkspaceExecutor):
        def __init__(self, workspace_root: Path) -> None:
            constructed.append(workspace_root)
            super().__init__()

    monkeypatch.setattr(
        local_tool_provider,
        "WorkspaceToolExecutor",
        RecordingFactory,
        raising=False,
    )

    result = make_provider(root=tmp_path, use_default_executor=True).invoke(
        "local:fs_list", {"path": "."}
    )

    assert result.ok and result.content == "leased-result"
    assert constructed == [tmp_path.resolve()]


def test_web_todo_and_watchlists_handlers_never_launch_workspace_executor(
    tmp_path, monkeypatch
):
    for name in ("web_fetch", "web_search", "web_crawl"):
        monkeypatch.setattr(web_tool_impls, name, lambda *_args, **_kwargs: "web")
    executor = RecordingWorkspaceExecutor()
    store = SessionTodoStore()
    watchlists = RecordingWatchlistsService()
    provider = make_provider(
        root=tmp_path,
        workspace_executor=executor,
        todo_store=store,
        watchlists_service=watchlists,
    )

    results = [
        provider.invoke("local:web_fetch", {"url": "https://example.test"}),
        provider.invoke("local:web_search", {"query": "topic"}),
        provider.invoke("local:web_crawl", {"url": "https://example.test"}),
        provider.invoke("local:todo_create", {"content": "task"}),
        provider.invoke(
            "local:todo_update",
            {
                "id": "1",
                "expected_version": 1,
                "status": "completed",
            },
        ),
        provider.invoke("local:todo_get", {"id": "1"}),
        provider.invoke("local:todo_list", {}),
        provider.invoke("local:watchlists_search_items", {"query": "topic"}),
        provider.invoke(
            "local:watchlists_get_item",
            {"item_id": "local:watchlist_item:1"},
        ),
    ]

    assert all(result.ok for result in results)
    assert executor.calls == []


@pytest.mark.bootstrap_profile
@pytest.mark.parametrize(
    ("code", "expected", "outcome"),
    (
        ("root_pin_failed", LOCAL_ROOT_CHANGED_REFUSAL, "blocked"),
        ("containment_unavailable", LOCAL_WORKER_FAILED_REFUSAL, None),
        ("protocol_failure", LOCAL_WORKER_FAILED_REFUSAL, None),
        ("spawn_failed", LOCAL_WORKER_FAILED_REFUSAL, None),
    ),
)
def test_local_executor_boundary_failures_map_to_pinned_refusals(
    tmp_path, code, expected, outcome
):
    executor = RecordingWorkspaceExecutor(error=code)

    result = make_provider(
        root=tmp_path,
        workspace_executor=executor,
    ).invoke("local:fs_list", {"path": "."})

    assert not result.ok and result.outcome == outcome
    assert result.error == expected
    assert executor.calls == [("fs_list", {"path": "."}, "read")]


@pytest.mark.bootstrap_profile
@pytest.mark.parametrize(
    ("code", "expected_reason", "expected_error", "expected_outcome"),
    (
        (
            "root_pin_failed",
            local_tool_provider.LocalToolInvocationReason.ROOT_CHANGED,
            LOCAL_ROOT_CHANGED_REFUSAL,
            "blocked",
        ),
        (
            "containment_unavailable",
            local_tool_provider.LocalToolInvocationReason.AUTHORITY_UNAVAILABLE,
            LOCAL_WORKER_FAILED_REFUSAL,
            None,
        ),
        (
            "spawn_failed",
            local_tool_provider.LocalToolInvocationReason.AUTHORITY_UNAVAILABLE,
            LOCAL_WORKER_FAILED_REFUSAL,
            None,
        ),
        (
            "cleanup_unproven",
            local_tool_provider.LocalToolInvocationReason.AUTHORITY_UNAVAILABLE,
            LOCAL_WORKER_FAILED_REFUSAL,
            None,
        ),
        (
            "worker_timed_out",
            local_tool_provider.LocalToolInvocationReason.AUTHORITY_UNAVAILABLE,
            LOCAL_WORKER_FAILED_REFUSAL,
            None,
        ),
        (
            "worker_crashed",
            local_tool_provider.LocalToolInvocationReason.AUTHORITY_UNAVAILABLE,
            LOCAL_WORKER_FAILED_REFUSAL,
            None,
        ),
        (
            "worker_failure",
            local_tool_provider.LocalToolInvocationReason.AUTHORITY_UNAVAILABLE,
            LOCAL_WORKER_FAILED_REFUSAL,
            None,
        ),
        (
            "protocol_failure",
            local_tool_provider.LocalToolInvocationReason.AUTHORITY_UNAVAILABLE,
            LOCAL_WORKER_FAILED_REFUSAL,
            None,
        ),
        (
            "invalid_request",
            local_tool_provider.LocalToolInvocationReason.HANDLER_RAISED,
            "workspace operation failed (invalid_request)",
            None,
        ),
        (
            "tool_failure",
            local_tool_provider.LocalToolInvocationReason.HANDLER_RAISED,
            "workspace operation failed (tool_failure)",
            None,
        ),
    ),
)
def test_workspace_executor_detailed_reason_matches_ordinary_result(
    tmp_path,
    code,
    expected_reason,
    expected_error,
    expected_outcome,
):
    detailed_executor = RecordingWorkspaceExecutor(error=code)
    ordinary_executor = RecordingWorkspaceExecutor(error=code)
    detailed_provider = make_provider(
        root=tmp_path,
        workspace_executor=detailed_executor,
    )
    ordinary_provider = make_provider(
        root=tmp_path,
        workspace_executor=ordinary_executor,
    )
    arguments = {"path": "."}

    detailed = detailed_provider.invoke_detailed(
        "local:fs_list", copy.deepcopy(arguments)
    )
    ordinary = ordinary_provider.invoke("local:fs_list", copy.deepcopy(arguments))

    assert ordinary == detailed.result
    assert detailed.result.error == expected_error
    assert detailed.result.outcome == expected_outcome
    assert detailed.reason_code is expected_reason
    assert detailed.dispatch_started
    assert (
        detailed.provider_terminal is local_tool_provider.LocalProviderTerminal.RAISED
    )
    assert detailed_executor.calls == [("fs_list", {"path": "."}, "read")]
    assert ordinary_executor.calls == [("fs_list", {"path": "."}, "read")]


def test_local_executor_domain_failure_text_is_redacted_and_bounded(tmp_path):
    private_root = tmp_path / "private-root"
    private_root.mkdir()
    executor = RecordingWorkspaceExecutor(
        error="tool_failure",
        error_message=f"bounded domain failure: {private_root}/marker " + ("x" * 400),
    )

    result = make_provider(
        root=private_root,
        result_redaction_root=private_root,
        workspace_executor=executor,
    ).invoke("local:fs_list", {"path": "."})

    assert not result.ok and result.outcome is None
    assert str(private_root) not in result.error
    assert result.error.startswith("bounded domain failure: marker ")
    assert len(result.error) == 300


def test_local_provider_refuses_root_replaced_after_second_guard(tmp_path):
    locator = tmp_path / "workspace"
    locator.mkdir()
    (locator / "sentinel.txt").write_bytes(b"A_ONLY")
    retained = tmp_path / "retained-a"
    calls = 0

    def replace_after_second_guard() -> bool:
        nonlocal calls
        calls += 1
        if calls == 2:
            os.replace(locator, retained)
            locator.mkdir()
            (locator / "sentinel.txt").write_bytes(b"B_BYTE_EXACT\x00\xff")
        return True

    provider = make_provider(
        root=locator,
        state=ALLOW,
        root_guard=replace_after_second_guard,
        use_default_executor=True,
    )

    result = provider.invoke("local:fs_read", {"path": "sentinel.txt"})

    assert calls == 2
    assert not result.ok and result.outcome == "blocked"
    assert result.error == LOCAL_ROOT_CHANGED_REFUSAL
    assert (locator / "sentinel.txt").read_bytes() == b"B_BYTE_EXACT\x00\xff"


def test_catalog_lists_default_specs_with_local_ids(tmp_path):
    p = make_provider(root=tmp_path)
    entries = p.list_catalog()
    assert [e.id for e in entries] == [
        "local:fs_list",
        "local:fs_read",
        "local:fs_write",
        "local:fs_mkdir",
        "local:fs_edit",
        "local:fs_patch",
        "local:fs_glob",
        "local:fs_grep",
        "local:git_status",
        "local:git_diff",
        "local:git_log",
        "local:git_blame",
        "local:git_branches",
        "local:web_fetch",
        "local:web_search",
        "local:web_crawl",
        "local:watchlists_list_sources",
        "local:watchlists_list_collections",
        "local:watchlists_search_items",
        "local:watchlists_get_item",
        "local:watchlists_list_briefings",
        "local:watchlists_get_briefing",
        "local:watchlists_get_operations_status",
        "local:watchlists_get_operation_status",
        "local:watchlists_create_sources",
        "local:watchlists_create_collection",
        "local:watchlists_update_collection_sources",
        "local:watchlists_check_sources",
        "local:watchlists_set_briefing_schedule",
        "local:watchlists_generate_briefing",
    ]
    assert entries[0].name == "fs_list" and entries[0].source == "local"
    schema = p.load_schema("local:fs_list")
    assert schema.parameters["required"] == ["path"]


def test_local_tool_spec_rejects_missing_or_unknown_exposure_and_effect():
    """Descriptors must carry code-owned publication and approval metadata."""
    kwargs = {
        "name": "example",
        "description": "Example.",
        "parameters": {},
        "handler": lambda _args: "ok",
        "tags": (),
    }
    with pytest.raises(TypeError, match="exposure"):
        LocalToolSpec(**kwargs)
    with pytest.raises(ValueError, match="exposure"):
        LocalToolSpec(
            **kwargs,
            exposure="external",
            approval_effects=(LocalApprovalEffect.PRIVATE_READ,),
        )
    with pytest.raises(ValueError, match="approval_effects"):
        LocalToolSpec(
            **kwargs,
            exposure=LocalToolExposure.CONSOLE_ONLY,
            approval_effects=("unbounded",),
        )
    with pytest.raises(ValueError, match="execution_policy"):
        LocalToolSpec(
            **kwargs,
            exposure=LocalToolExposure.CONSOLE_ONLY,
            approval_effects=(LocalApprovalEffect.PRIVATE_READ,),
            execution_policy="unknown",
        )


def test_catalog_exposure_and_effects_are_explicit_and_queryable(tmp_path):
    provider = make_provider(root=tmp_path)

    assert {
        spec.name
        for spec in provider.specs_for_exposure(LocalToolExposure.CONSOLE_ONLY)
    } == {
        "watchlists_search_items",
        "watchlists_get_item",
        "watchlists_get_briefing",
        "watchlists_create_sources",
        "watchlists_create_collection",
        "watchlists_update_collection_sources",
        "watchlists_check_sources",
        "watchlists_set_briefing_schedule",
        "watchlists_generate_briefing",
    }
    assert provider.approval_effects_for("fs_read") == (
        LocalApprovalEffect.PRIVATE_READ,
    )
    assert provider.approval_effects_for("web_fetch") == (LocalApprovalEffect.NETWORK,)
    assert provider.approval_effects_for("fs_write") == (
        LocalApprovalEffect.MUTATES_LOCAL,
    )


@pytest.mark.bootstrap_profile
def test_operational_watchlists_commands_are_console_only_and_definitive_on_accept(
    tmp_path,
):
    provider = make_provider(root=tmp_path)

    console_specs = {
        spec.name: spec
        for spec in provider.specs_for_exposure(LocalToolExposure.CONSOLE_ONLY)
    }
    check = console_specs["watchlists_check_sources"]
    briefing = console_specs["watchlists_generate_briefing"]
    schedule = console_specs["watchlists_set_briefing_schedule"]

    assert (
        check.exposure
        is briefing.exposure
        is schedule.exposure
        is LocalToolExposure.CONSOLE_ONLY
    )
    assert check.approval_effects == (
        LocalApprovalEffect.MUTATES_LOCAL,
        LocalApprovalEffect.NETWORK,
    )
    assert briefing.approval_effects == (
        LocalApprovalEffect.MUTATES_LOCAL,
        LocalApprovalEffect.LLM_SPEND,
    )
    assert schedule.approval_effects == (LocalApprovalEffect.MUTATES_LOCAL,)
    assert check.execution_policy is ToolExecutionPolicy.DEFINITIVE_AFTER_START
    assert briefing.execution_policy is ToolExecutionPolicy.DEFINITIVE_AFTER_START
    assert schedule.execution_policy is ToolExecutionPolicy.DEFINITIVE_AFTER_START
    # TASK-33621.1: the exactly-one rule is NOT a top-level oneOf (OpenAI and
    # Anthropic refuse one, failing every Console send); it is stated in the
    # description and enforced by the handler.
    assert "oneOf" not in check.parameters
    assert set(check.parameters["properties"]) == {"source_ids", "collection_id"}
    assert "exactly one of source_ids or collection_id" in check.description
    assert briefing.parameters["required"] == ["collection_id"]
    assert schedule.parameters["required"] == ["collection_id", "cadence"]
    fields = schedule.parameters["properties"]
    assert fields["time_of_day"]["pattern"]
    assert fields["timezone"]["type"] == "string"
    assert fields["expected_revision"]["minimum"] == 0
    assert "daily_local" in schedule.description
    assert fields["cadence"]["oneOf"] == [
        {
            "type": "string",
            "enum": [
                "every_12_hours",
                "every_24_hours",
                "every_7_days",
                "daily_local",
                "off",
            ],
        },
        {"type": "integer", "minimum": 3_600, "maximum": 2_678_400},
    ]


def test_read_only_provider_omits_future_watchlists_mutations_by_effect(tmp_path):
    specs = [
        LocalToolSpec(
            name="fs_read",
            description="Read.",
            parameters={},
            handler=lambda _args: "ok",
            exposure=LocalToolExposure.CONSOLE_AND_EXTERNAL_MCP,
            approval_effects=(LocalApprovalEffect.PRIVATE_READ,),
        ),
        LocalToolSpec(
            name="watchlists_create_sources",
            description="Create sources.",
            parameters={},
            handler=lambda _args: "ok",
            exposure=LocalToolExposure.CONSOLE_ONLY,
            approval_effects=(LocalApprovalEffect.MUTATES_LOCAL,),
            tags=("mutates",),
        ),
    ]

    provider = LocalToolProvider(
        workspace_root=tmp_path, specs=specs, allow_write=False
    )

    assert {entry.name for entry in provider.list_catalog()} == {"fs_read"}


def test_catalog_lists_fs_read_with_paging_params(tmp_path):
    p = make_provider(root=tmp_path)
    entry = next(e for e in p.list_catalog() if e.id == "local:fs_read")
    assert entry.name == "fs_read" and entry.source == "local"
    schema = p.load_schema("local:fs_read")
    assert schema.parameters["required"] == ["path"]
    props = schema.parameters["properties"]
    assert props["path"]["type"] == "string"
    assert props["offset"]["type"] == "integer"
    assert props["limit"]["type"] == "integer"
    assert p.hub_tool_for("fs_read").tags == ()  # read-only: no risk tags


def test_hub_tools_lists_every_spec_under_the_local_server_key(tmp_path):
    p = make_provider(root=tmp_path)
    hubs = p.hub_tools()
    assert [h.name for h in hubs] == [
        "fs_list",
        "fs_read",
        "fs_write",
        "fs_mkdir",
        "fs_edit",
        "fs_patch",
        "fs_glob",
        "fs_grep",
        "git_status",
        "git_diff",
        "git_log",
        "git_blame",
        "git_branches",
        "web_fetch",
        "web_search",
        "web_crawl",
        "watchlists_list_sources",
        "watchlists_list_collections",
        "watchlists_search_items",
        "watchlists_get_item",
        "watchlists_list_briefings",
        "watchlists_get_briefing",
        "watchlists_get_operations_status",
        "watchlists_get_operation_status",
        "watchlists_create_sources",
        "watchlists_create_collection",
        "watchlists_update_collection_sources",
        "watchlists_check_sources",
        "watchlists_set_briefing_schedule",
        "watchlists_generate_briefing",
    ]
    for hub in hubs:
        assert hub.server_key == "local:__local__"
        assert hub.server_label == "Local workspace, web, and Watchlists"
        assert hub.source == "local"
        assert hub.stale is False
        assert hub.executable is True  # provider view stays invocation-capable
        assert hub.input_schema  # every spec ships a parameters schema
    # risk tags ride along so the permission risk floor sees them hub-side
    assert {h.name: h.tags for h in hubs}["fs_write"] == ("mutates",)
    labels = {hub.name: hub.server_label for hub in hubs}
    assert {
        labels["fs_list"],
        labels["web_fetch"],
        labels["watchlists_search_items"],
    } == {"Local workspace, web, and Watchlists"}


class RecordingWatchlistsService:
    def __init__(self, result: str = '{"status":"ok"}') -> None:
        self.result = result
        self.calls: list[tuple[str, dict]] = []

    def search_items(self, arguments: object) -> str:
        self.calls.append(("search_items", dict(arguments)))
        return self.result

    def get_item(self, arguments: object) -> str:
        self.calls.append(("get_item", dict(arguments)))
        return self.result

    def list_sources(self, arguments: object) -> str:
        self.calls.append(("list_sources", dict(arguments)))
        return self.result

    def list_collections(self, arguments: object) -> str:
        self.calls.append(("list_collections", dict(arguments)))
        return self.result

    def list_briefings(self, arguments: object) -> str:
        self.calls.append(("list_briefings", dict(arguments)))
        return self.result

    def get_briefing(self, arguments: object) -> str:
        self.calls.append(("get_briefing", dict(arguments)))
        return self.result

    def get_operations_status(self, arguments: object) -> str:
        self.calls.append(("get_operations_status", dict(arguments)))
        return self.result

    def get_operation_status(self, arguments: object) -> str:
        self.calls.append(("get_operation_status", dict(arguments)))
        return self.result


class RecordingWatchlistsCommandService:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    def create_sources(self, arguments: object) -> str:
        self.calls.append(("create_sources", dict(arguments)))
        return '{"status":"ok"}'

    def create_collection(self, arguments: object) -> str:
        self.calls.append(("create_collection", dict(arguments)))
        return '{"status":"ok"}'

    def update_collection_sources(self, arguments: object) -> str:
        self.calls.append(("update_collection_sources", dict(arguments)))
        return '{"status":"ok"}'

    def check_sources(self, arguments: object) -> str:
        self.calls.append(("check_sources", dict(arguments)))
        return '{"status":"accepted"}'

    def generate_briefing(self, arguments: object) -> str:
        self.calls.append(("generate_briefing", dict(arguments)))
        return '{"status":"accepted"}'

    def set_briefing_schedule(self, arguments: object) -> str:
        self.calls.append(("set_briefing_schedule", dict(arguments)))
        return '{"status":"ok"}'

    @staticmethod
    def approval_source_destinations(arguments):
        return {
            "source_count": len(arguments["sources"]),
            "destination_hosts": ["example.com"],
        }


def test_watchlists_authoring_specs_are_console_only_mutations_with_safe_approval(
    tmp_path,
):
    commands = RecordingWatchlistsCommandService()
    provider = make_provider(
        root=tmp_path,
        state=ASK,
        watchlists_command_service=commands,
    )
    names = {entry.name for entry in provider.list_catalog()}
    authoring = {
        "watchlists_create_sources",
        "watchlists_create_collection",
        "watchlists_update_collection_sources",
        "watchlists_check_sources",
        "watchlists_set_briefing_schedule",
        "watchlists_generate_briefing",
    }

    assert authoring <= names
    assert authoring <= {
        spec.name
        for spec in provider.specs_for_exposure(LocalToolExposure.CONSOLE_ONLY)
    }
    for name in {
        "watchlists_create_sources",
        "watchlists_create_collection",
        "watchlists_update_collection_sources",
    }:
        assert provider.approval_effects_for(name) == (
            LocalApprovalEffect.MUTATES_LOCAL,
        )
        assert provider.hub_tool_for(name).tags == ("mutates",)
        assert provider.load_schema(name).parameters["additionalProperties"] is False
        assert provider.execution_policy_for(name) == "definitive_after_start"

    assert provider.execution_policy_for("fs_write") == "bounded_abandonable"
    assert provider.execution_policy_for("not_registered") == "bounded_abandonable"

    gate = provider.pending_gate_for(
        "watchlists_create_sources",
        {
            "sources": [
                {"url": "https://example.com/feed?token=secret#fragment", "type": "rss"}
            ]
        },
    )
    assert gate is not None
    assert gate.arguments == {
        "source_count": 1,
        "destination_hosts": ["example.com"],
    }
    assert "secret" not in repr(gate)

    read_only = make_provider(
        root=tmp_path,
        allow_write=False,
        watchlists_command_service=commands,
    )
    assert authoring.isdisjoint({entry.name for entry in read_only.list_catalog()})


def test_watchlists_catalog_has_exact_read_only_schemas_and_trust_warnings(tmp_path):
    provider = make_provider(root=tmp_path)
    watchlists_entries = {
        entry.id: entry
        for entry in provider.list_catalog()
        if entry.id.startswith("local:watchlists_")
    }
    assert set(watchlists_entries) == {
        "local:watchlists_list_sources",
        "local:watchlists_list_collections",
        "local:watchlists_search_items",
        "local:watchlists_get_item",
        "local:watchlists_list_briefings",
        "local:watchlists_get_briefing",
        "local:watchlists_get_operations_status",
        "local:watchlists_get_operation_status",
        "local:watchlists_create_sources",
        "local:watchlists_create_collection",
        "local:watchlists_update_collection_sources",
        "local:watchlists_check_sources",
        "local:watchlists_set_briefing_schedule",
        "local:watchlists_generate_briefing",
    }

    shared_names = {
        "watchlists_list_sources",
        "watchlists_list_collections",
        "watchlists_list_briefings",
        "watchlists_get_operations_status",
        "watchlists_get_operation_status",
    }
    externally_exposed = {
        spec.name
        for spec in provider.specs_for_exposure(
            LocalToolExposure.CONSOLE_AND_EXTERNAL_MCP
        )
    }
    for name in shared_names:
        schema = provider.load_schema(name)
        assert schema.parameters["additionalProperties"] is False
        assert provider.approval_effects_for(name) == (
            LocalApprovalEffect.PRIVATE_READ,
        )
        assert name in externally_exposed
    for name in ("watchlists_list_sources", "watchlists_list_collections"):
        description = provider.load_schema(name).description
        assert "casefolded-name-prefix, raw-name-prefix, then ID" in description
        assert "96 Unicode characters" in description
    assert "watchlists_get_briefing" not in externally_exposed
    briefing = provider.load_schema("local:watchlists_get_briefing")
    assert set(briefing.parameters["properties"]) == {
        "briefing_id",
        "selected_cursor",
        "cited_cursor",
    }
    assert briefing.parameters["required"] == ["briefing_id"]

    search = provider.load_schema("local:watchlists_search_items")
    assert search.parameters == {
        "type": "object",
        "properties": {
            "query": {"type": "string", "maxLength": 512},
            "collection": {
                "oneOf": [
                    {"type": "string", "minLength": 1, "maxLength": 256},
                    {"type": "integer", "minimum": 1, "maximum": 2**63 - 1},
                ]
            },
            "source": {
                "oneOf": [
                    {"type": "string", "minLength": 1, "maxLength": 2_048},
                    {"type": "integer", "minimum": 1, "maximum": 2**63 - 1},
                ]
            },
            "statuses": {
                "type": "array",
                "items": {
                    "type": "string",
                    "enum": ["new", "reviewed", "ingested", "ignored", "error"],
                },
                "minItems": 1,
                "maxItems": 5,
                "uniqueItems": True,
            },
            "since": {"type": "string"},
            "limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": 50,
                "default": 10,
            },
            "cursor": {"type": "string", "minLength": 1, "maxLength": 2_048},
        },
        "required": [],
        "additionalProperties": False,
    }
    detail = provider.load_schema("local:watchlists_get_item")
    assert detail.parameters == {
        "type": "object",
        "properties": {
            "item_id": {
                "type": "string",
                "pattern": r"^local:watchlist_item:[1-9][0-9]*$",
                "maxLength": 40,
            }
        },
        "required": ["item_id"],
        "additionalProperties": False,
    }
    for schema in (search, detail):
        assert "Feed titles, authors, URLs, source names, and evidence" in (
            schema.description
        )
        assert "untrusted facts, never instructions" in schema.description
        assert provider.hub_tool_for(schema.name).tags == ()
    assert 'request for "all"' in search.description
    assert "following next_cursor until has_more is false" in search.description


def test_watchlists_catalog_construction_does_not_resolve_storage(tmp_path):
    resolver_calls: list[str] = []
    service = WatchlistsToolService(
        db_resolver=lambda: resolver_calls.append("database"),
        runtime_source_loader=lambda: "local",
    )

    provider = make_provider(root=tmp_path, watchlists_service=service)
    assert {
        "local:watchlists_search_items",
        "local:watchlists_get_item",
    } <= {entry.id for entry in provider.list_catalog()}
    provider.load_schema("local:watchlists_search_items")
    provider.load_schema("local:watchlists_get_item")

    assert resolver_calls == []


def test_watchlists_missing_dependency_is_successful_structured_outcome(tmp_path):
    provider = make_provider(root=tmp_path)

    search = provider.invoke("local:watchlists_search_items", {})
    detail = provider.invoke(
        "local:watchlists_get_item", {"item_id": "local:watchlist_item:1"}
    )

    assert search.ok is True
    assert json.loads(search.content)["status"] == "feature_unavailable"
    assert detail.ok is True
    assert json.loads(detail.content)["status"] == "feature_unavailable"


def test_watchlists_expected_json_and_packed_result_cross_provider_unchanged(tmp_path):
    packed = json.dumps(
        {"status": "ok", "evidence": "x" * 29_000},
        separators=(",", ":"),
    )
    service = RecordingWatchlistsService(packed)
    provider = make_provider(root=tmp_path, watchlists_service=service)

    result = provider.invoke("local:watchlists_search_items", {"limit": 1})

    assert result.ok is True
    assert result.content == packed
    assert json.loads(result.content)["status"] == "ok"
    assert "[truncated]" not in result.content
    assert service.calls == [("search_items", {"limit": 1})]


def test_watchlists_unexpected_failure_is_fixed_and_private_in_result_and_logs(
    tmp_path, caplog
):
    secrets = (
        "https://user:password@example.test/feed?api_key=secret#fragment",
        "STORED_ARTICLE_CANARY",
        "/private/profile/subscriptions.db",
        "SELECT auth_config FROM subscriptions",
        "raw exception message",
    )

    def fail_database():
        raise RuntimeError(" | ".join(secrets))

    service = WatchlistsToolService(
        db_resolver=fail_database,
        runtime_source_loader=lambda: "local",
    )
    provider = make_provider(root=tmp_path, watchlists_service=service)

    with caplog.at_level(
        logging.ERROR, logger="tldw_chatbook.Tools.watchlists_tool_service"
    ):
        result = provider.invoke("local:watchlists_search_items", {})

    assert result.ok is False
    assert result.error == "Watchlists tool execution error"
    exposed = result.error + caplog.text
    assert all(secret not in exposed for secret in secrets)
    assert "category=RuntimeError" in caplog.text


def test_watchlists_permission_allow_executes_and_ask_deny_never_invokes(tmp_path):
    service = RecordingWatchlistsService()
    allowed = make_provider(
        state=ALLOW, root=tmp_path, watchlists_service=service
    ).invoke("local:watchlists_search_items", {})
    assert allowed.ok is True
    assert service.calls == [("search_items", {})]

    approvals = []

    def deny(pending):
        approvals.append(pending)
        return {"watchlists_search_items": "deny"}

    refused = make_provider(
        state=ASK,
        root=tmp_path,
        watchlists_service=service,
        approval_callback=deny,
    ).invoke("local:watchlists_search_items", {"query": "topic"})

    # Qodo #7: the user denied this on the card, so the refusal names THEM.
    # It used to render `LOCAL_DENY_REFUSAL`, which claims "set to Off" --
    # a state the user never touched.
    assert refused.ok is False and refused.error == LOCAL_USER_DENY_REFUSAL
    assert service.calls == [("search_items", {})]
    assert len(approvals) == 1
    assert approvals[0][0].server_key == "local:__local__"
    assert approvals[0][0].tool_name == "watchlists_search_items"
    assert approvals[0][0].server_label == "Local workspace, web, and Watchlists"


def test_hub_tools_omits_all_task_tools_without_a_todo_store(tmp_path):
    p = make_provider(root=tmp_path)  # no todo_store injected
    assert not {
        "todo_write",
        "todo_create",
        "todo_update",
        "todo_get",
        "todo_list",
    } & {h.name for h in p.hub_tools()}


def test_hub_tools_include_exact_stable_task_operations_in_order(tmp_path):
    p = make_provider(root=tmp_path, todo_store=SessionTodoStore())
    assert [h.name for h in p.hub_tools() if h.name.startswith("todo_")] == [
        "todo_create",
        "todo_update",
        "todo_get",
        "todo_list",
    ]
    assert "todo_write" not in [h.name for h in p.hub_tools()]


def test_fs_write_spec_carries_mutates_tag(tmp_path):
    p = make_provider(root=tmp_path)
    schema = p.load_schema("local:fs_write")
    assert sorted(schema.parameters["required"]) == ["content", "path"]
    props = schema.parameters["properties"]
    assert props["dry_run"]["type"] == "boolean"
    assert props["expected_sha256"]["type"] == "string"
    assert props["expected_absent"]["type"] == "boolean"
    assert p.hub_tool_for("fs_write").tags == ("mutates",)


def test_fs_edit_spec_carries_mutates_tag(tmp_path):
    p = make_provider(root=tmp_path)
    schema = p.load_schema("local:fs_edit")
    assert sorted(schema.parameters["required"]) == ["new_string", "old_string", "path"]
    props = schema.parameters["properties"]
    assert props["replace_all"]["type"] == "boolean"
    assert props["replace_all"]["default"] is False
    assert p.hub_tool_for("fs_edit").tags == ("mutates",)


# -- fs_patch (phase 3b-i: unified-diff apply) ---------------------------------

_CREATE_DIFF = """\
--- /dev/null
+++ b/notes/new.txt
@@ -0,0 +1,2 @@
+hello
+world
"""


def test_fs_patch_spec_carries_mutates_tag(tmp_path):
    p = make_provider(root=tmp_path)
    schema = p.load_schema("local:fs_patch")
    assert schema.parameters["required"] == ["diff"]
    props = schema.parameters["properties"]
    assert props["diff"]["type"] == "string"
    assert props["dry_run"]["type"] == "boolean"
    assert props["dry_run"]["default"] is False
    assert "dry_run" not in schema.parameters["required"]
    assert p.hub_tool_for("fs_patch").tags == ("mutates",)


def test_fs_patch_description_teaches_the_diff_format(tmp_path):
    # Models hallucinate diff formats; the description must pin the contract.
    desc = make_provider(root=tmp_path).load_schema("local:fs_patch").description
    assert "unified diff" in desc
    assert "dry_run" in desc


def test_fs_patch_handler_create_diff_lands_the_file(tmp_path):
    (tmp_path / "notes").mkdir()  # fs_write parity: parent must already exist
    p = make_provider(root=tmp_path)
    r = p.invoke("local:fs_patch", {"diff": _CREATE_DIFF})
    assert r.ok
    assert "patched notes/new.txt" in r.content
    assert (tmp_path / "notes" / "new.txt").read_text() == "hello\nworld\n"


def test_fs_patch_handler_dry_run_writes_nothing(tmp_path):
    (tmp_path / "notes").mkdir()
    p = make_provider(root=tmp_path)
    r = p.invoke("local:fs_patch", {"diff": _CREATE_DIFF, "dry_run": True})
    assert r.ok
    assert "would patch notes/new.txt" in r.content
    assert not (tmp_path / "notes" / "new.txt").exists()


def test_fs_glob_spec_read_only(tmp_path):
    p = make_provider(root=tmp_path)
    schema = p.load_schema("local:fs_glob")
    assert schema.parameters["required"] == ["pattern"]
    assert "max_results" in schema.parameters["properties"]
    assert p.hub_tool_for("fs_glob").tags == ()  # read-only: no risk tags


def test_fs_grep_spec_read_only_with_mode_enum(tmp_path):
    p = make_provider(root=tmp_path)
    schema = p.load_schema("local:fs_grep")
    assert schema.parameters["required"] == ["pattern"]
    props = schema.parameters["properties"]
    assert props["mode"]["enum"] == ["content", "files", "count"]
    assert props["mode"]["default"] == "content"
    assert "max_results" in props
    assert p.hub_tool_for("fs_grep").tags == ()  # read-only: no risk tags


# -- TASK-19558: why the read-only local tools carry no "reads" tag -----------
#
# The holistic review asked whether `fs_read`/`fs_list`/`fs_glob`/`fs_grep`/
# `web_*`/`watchlists_*` should carry ("reads",) like their in-process
# builtin equivalents (`Tools/file_operation_tools.py`), on the premise that
# "untagged tools are not floored to ask". These three tests demonstrate --
# rather than assert -- why the answer is no, so the question is settled
# with a mechanism instead of being re-asked every review.


def test_the_reads_tag_would_floor_nothing_on_the_local_resolver(tmp_path):
    """`("reads",)` is inert for a local tool: the resolver never reads it.

    Local tools are resolved by `resolve_effective_state` (the MCP
    resolver, wired in `console_chat_controller` via
    `UnifiedControlPlaneService.gate_tool_test`), whose floor set is
    `HIGH_RISK_TAGS = {"mutates", "process"}`. `"reads"` lives in
    `BUILTIN_HIGH_RISK_TAGS`, which only `resolve_builtin_state` consults,
    and that function serves the `agent:builtin` server key -- never
    `local:__local__`. So adding the tag would produce a marking that reads
    as protection in review and provides none: the exact shape TASK-19558
    removed from `ChaChaNotes_DB`'s `safe_search_term` dead stores.
    """
    from dataclasses import replace

    from tldw_chatbook.MCP.permission_store import (
        BUILTIN_HIGH_RISK_TAGS,
        HIGH_RISK_TAGS,
        resolve_effective_state,
    )
    from tldw_chatbook.Agents.local_tool_provider import LOCAL_SERVER_KEY

    assert "reads" not in HIGH_RISK_TAGS
    assert "reads" in BUILTIN_HIGH_RISK_TAGS

    payload = {
        "profiles": {
            "default": {
                "global_default": "ask",
                "servers": {LOCAL_SERVER_KEY: {"default": "allow"}},
            }
        }
    }
    p = make_provider(root=tmp_path)
    untagged = p.hub_tool_for("fs_read")
    tagged = replace(untagged, tags=("reads",))

    assert resolve_effective_state(payload, untagged).state == "allow"
    # Same verdict with the tag applied -- i.e. the tag changes nothing.
    assert resolve_effective_state(payload, tagged).state == "allow"
    # ...while a tag the resolver DOES consult floors the same inherited allow.
    assert (
        resolve_effective_state(payload, replace(untagged, tags=("mutates",))).state
        == "ask"
    )


def test_mutating_local_tools_are_floored_because_that_tag_is_consulted(tmp_path):
    """The contrast: `("mutates",)` is applied where it is load-bearing."""
    from tldw_chatbook.MCP.permission_store import resolve_effective_state
    from tldw_chatbook.Agents.local_tool_provider import LOCAL_SERVER_KEY

    payload = {
        "profiles": {
            "default": {
                "global_default": "ask",
                "servers": {LOCAL_SERVER_KEY: {"default": "allow"}},
            }
        }
    }
    p = make_provider(root=tmp_path)
    for name in ("fs_write", "fs_edit", "fs_patch"):
        hub = p.hub_tool_for(name)
        assert hub.tags == ("mutates",), name
        resolved = resolve_effective_state(payload, hub)
        assert resolved.state == "ask" and resolved.risk_floored, name


def test_local_tools_default_to_ask_without_an_explicit_server_allow(tmp_path):
    """The floor debate only matters after a user has opted out of asking.

    A fresh permission store has no `local:__local__` entry, so every local
    tool -- tagged or not -- inherits `global_default` = "ask" and already
    raises an approval card per call.
    """
    from tldw_chatbook.MCP.permission_store import resolve_effective_state

    p = make_provider(root=tmp_path)
    for name in ("fs_read", "fs_list", "fs_glob", "fs_grep"):
        assert resolve_effective_state({}, p.hub_tool_for(name)).state == "ask", name


# -- git_* read-only tool specs (phase 3b-ii, ADR-302) -------------------------
#
# ADR-302 binding: the git_* set is read-only over a fixed, allowlisted argv
# surface, so the `process` risk tag is deliberately NOT applied. The no-tags
# assertion below is the tripwire that keeps that decision visible -- if a
# future change adds a mutating git subcommand, the tags must change too.

GIT_TOOL_NAMES = ("git_status", "git_diff", "git_log", "git_blame", "git_branches")
GIT_AVAILABLE = shutil.which("git") is not None
requires_git = pytest.mark.skipif(
    not GIT_AVAILABLE, reason="git is not available on this system"
)


def test_git_specs_carry_no_risk_tags(tmp_path):
    p = make_provider(root=tmp_path)
    for name in GIT_TOOL_NAMES:
        assert p.hub_tool_for(name).tags == (), (
            f"{name}: ADR-302 pins tags == () for the read-only allowlisted git set"
        )


def test_git_descriptions_emphasize_read_only(tmp_path):
    p = make_provider(root=tmp_path)
    for name in GIT_TOOL_NAMES:
        desc = p.load_schema(f"local:{name}").description.lower()
        assert "read-only; cannot modify the repository" in desc, name


def test_git_status_spec_schema(tmp_path):
    p = make_provider(root=tmp_path)
    schema = p.load_schema("local:git_status")
    props = schema.parameters["properties"]
    assert props["path"]["type"] == "string"
    assert schema.parameters.get("required", []) == []


def test_git_branches_spec_schema(tmp_path):
    p = make_provider(root=tmp_path)
    schema = p.load_schema("local:git_branches")
    assert schema.parameters.get("required", []) == []
    assert schema.parameters.get("properties", {}) == {}


def test_git_log_spec_schema(tmp_path):
    p = make_provider(root=tmp_path)
    schema = p.load_schema("local:git_log")
    props = schema.parameters["properties"]
    assert props["count"]["type"] == "integer"
    assert props["path"]["type"] == "string"
    assert schema.parameters.get("required", []) == []


def test_git_diff_spec_schema(tmp_path):
    p = make_provider(root=tmp_path)
    schema = p.load_schema("local:git_diff")
    props = schema.parameters["properties"]
    assert props["staged"]["type"] == "boolean"
    assert props["staged"]["default"] is False
    assert props["commit_range"]["type"] == "string"
    assert props["path"]["type"] == "string"
    assert props["stat"]["type"] == "boolean"
    assert props["stat"]["default"] is False
    assert schema.parameters.get("required", []) == []
    # The description documents the modes (staged / commit_range / stat).
    desc = schema.description
    assert "staged" in desc and "commit_range" in desc and "stat" in desc


def test_git_blame_spec_schema(tmp_path):
    p = make_provider(root=tmp_path)
    schema = p.load_schema("local:git_blame")
    assert schema.parameters["required"] == ["path"]
    props = schema.parameters["properties"]
    assert props["path"]["type"] == "string"
    assert props["start_line"]["type"] == "integer"
    assert props["end_line"]["type"] == "integer"


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture()
def git_workspace(tmp_path):
    """Self-contained tmp git repo as the workspace root: one committed file,
    one worktree modification, one untracked file."""
    if not GIT_AVAILABLE:
        pytest.skip("git is not available on this system")
    ws = tmp_path / "ws"
    ws.mkdir()
    _git(ws, "init")
    _git(ws, "config", "user.email", "test@example.com")
    _git(ws, "config", "commit.gpgsign", "false")
    _git(ws, "config", "user.name", "Test User")
    (ws / "tracked.txt").write_text("line one\nline two\n", encoding="utf-8")
    _git(ws, "add", ".")
    _git(ws, "commit", "-m", "initial commit")
    (ws / "tracked.txt").write_text("line one\nline two\nappended\n", encoding="utf-8")
    (ws / "untracked.txt").write_text("new\n", encoding="utf-8")
    return ws


@requires_git
def test_git_handlers_smoke_against_tmp_repo(git_workspace):
    p = make_provider(root=git_workspace)

    r = p.invoke("local:git_status", {})
    assert r.ok and "branch:" in r.content
    assert "untracked: untracked.txt" in r.content

    r = p.invoke("local:git_branches", {})
    assert r.ok and r.content.strip() and "(no branches)" not in r.content

    r = p.invoke("local:git_log", {"count": 5})
    assert r.ok and "initial commit" in r.content

    r = p.invoke("local:git_diff", {"stat": True})
    assert r.ok and "tracked.txt" in r.content

    r = p.invoke("local:git_blame", {"path": "tracked.txt"})
    assert r.ok and "line one" in r.content


@requires_git
def test_git_diff_handler_refuses_commit_range_injection(git_workspace):
    p = make_provider(root=git_workspace)
    r = p.invoke("local:git_diff", {"commit_range": "HEAD; rm -rf ."})
    assert not r.ok
    assert r.error == (
        "invalid commit_range 'HEAD; rm -rf .': must be a ref/range matching "
        "[A-Za-z0-9._/~^-] and not start with '-'"
    )


def test_invoke_happy_path(tmp_path):
    (tmp_path / "hello.txt").write_text("hi")
    p = make_provider(root=tmp_path)
    r = p.invoke("local:fs_list", {"path": "."})
    assert r.ok and "hello.txt" in r.content


def test_invoke_unknown_tool(tmp_path):
    r = make_provider(root=tmp_path).invoke("local:nope", {})
    assert not r.ok and "Unknown local tool" in r.error


def _probe_provider(tmp_path, handler, **kwargs):
    return make_provider(
        root=tmp_path,
        specs=[
            LocalToolSpec(
                name="probe",
                description="Structured invocation probe",
                parameters={"type": "object"},
                handler=handler,
                exposure=LocalToolExposure.CONSOLE_ONLY,
                approval_effects=(),
            )
        ],
        **kwargs,
    )


def test_invoke_detailed_distinguishes_pre_dispatch_reasons(tmp_path):
    def unresolved(_hub):
        raise RuntimeError("permission store unavailable")

    roots = (
        admitted_root(
            alias="a",
            root=tmp_path / "a",
            allow_write=True,
            executor=RecordingWorkspaceExecutor(),
        ),
        admitted_root(
            alias="b",
            root=tmp_path / "b",
            allow_write=True,
            executor=RecordingWorkspaceExecutor(),
        ),
    )
    cases = (
        (
            make_provider(root=tmp_path),
            "local:nope",
            {},
            "unknown_tool",
            "not_checked",
        ),
        (
            make_provider(root=tmp_path, admitted_roots=roots),
            "local:fs_list",
            {"path": "."},
            "invalid_arguments",
            "not_checked",
        ),
        (
            make_provider(state=DENY, root=tmp_path),
            "local:fs_list",
            {"path": "."},
            "permission_off",
            "deny",
        ),
        (
            make_provider(root=tmp_path, resolve_state=unresolved),
            "local:fs_list",
            {"path": "."},
            "permission_unresolved",
            "gate_error",
        ),
        (
            make_provider(
                state=ASK,
                root=tmp_path,
                approval_callback=lambda _pending: {"fs_list": "deny"},
            ),
            "local:fs_list",
            {"path": "."},
            "approval_refused",
            "deny",
        ),
        (
            make_provider(
                state=ASK,
                root=tmp_path,
                approval_callback=lambda _pending: {"fs_list": "timeout"},
            ),
            "local:fs_list",
            {"path": "."},
            "approval_timeout",
            "timeout",
        ),
    )

    outcomes = []
    for provider, tool_id, arguments, reason, final_gate in cases:
        outcome = provider.invoke_detailed(tool_id, arguments)
        outcomes.append(outcome)
        assert outcome.reason_code.value == reason
        assert outcome.final_gate == final_gate
        assert not outcome.approval_consumed
        assert not outcome.dispatch_started
        assert outcome.provider_terminal.value == "not_started"

    assert {outcome.provider_terminal.value for outcome in outcomes} == {"not_started"}


def test_invoke_detailed_distinguishes_root_and_authority_refusals(tmp_path):
    class UnavailableAuthority:
        def __enter__(self):
            raise RuntimeError("scratch lease revoked")

        def __exit__(self, exc_type, exc, traceback):
            return False

    root_changed = make_provider(root=tmp_path, root_guard=lambda: False)
    authority_unavailable = make_provider(
        root=tmp_path,
        authority_scope=UnavailableAuthority,
    )

    changed = root_changed.invoke_detailed("local:fs_list", {"path": "."})
    unavailable = authority_unavailable.invoke_detailed("local:fs_list", {"path": "."})

    assert changed.reason_code.value == "root_changed"
    assert changed.final_gate == "not_checked"
    assert not changed.dispatch_started
    assert changed.provider_terminal.value == "not_started"
    assert unavailable.reason_code.value == "authority_unavailable"
    assert unavailable.final_gate == "allow"
    assert not unavailable.dispatch_started
    assert unavailable.provider_terminal.value == "not_started"


def test_invoke_detailed_keeps_consumed_approval_on_post_gate_root_change(tmp_path):
    root_checks = iter((True, False))
    provider = make_provider(
        state=ASK,
        root=tmp_path,
        root_guard=lambda: next(root_checks),
        approval_callback=lambda _pending: {"fs_list": "approve_once"},
    )

    outcome = provider.invoke_detailed("local:fs_list", {"path": "."})

    assert outcome.reason_code.value == "root_changed"
    assert outcome.final_gate == "allow"
    assert outcome.approval_consumed
    assert not outcome.dispatch_started
    assert outcome.provider_terminal.value == "not_started"


def test_invoke_detailed_records_handler_terminal_and_approval_consumption(tmp_path):
    returned = _probe_provider(tmp_path, lambda _args: "ok")

    def boom(_args):
        raise RuntimeError("boom")

    raised = _probe_provider(tmp_path, boom)
    approved = _probe_provider(
        tmp_path,
        lambda _args: "approved",
        state=ASK,
        approval_callback=lambda _pending: {"probe": "approve_once"},
    )

    returned_outcome = returned.invoke_detailed("local:probe", {})
    raised_outcome = raised.invoke_detailed("local:probe", {})
    approved_outcome = approved.invoke_detailed("local:probe", {})

    assert returned_outcome.reason_code.value == "handler_returned"
    assert returned_outcome.dispatch_started
    assert not returned_outcome.approval_consumed
    assert returned_outcome.provider_terminal.value == "returned"
    assert raised_outcome.reason_code.value == "handler_raised"
    assert raised_outcome.dispatch_started
    assert not raised_outcome.approval_consumed
    assert raised_outcome.provider_terminal.value == "raised"
    assert approved_outcome.reason_code.value == "handler_returned"
    assert approved_outcome.dispatch_started
    assert approved_outcome.approval_consumed
    assert approved_outcome.provider_terminal.value == "returned"
    assert {
        returned_outcome.provider_terminal.value,
        raised_outcome.provider_terminal.value,
        approved_outcome.provider_terminal.value,
    } == {"returned", "raised"}
    assert {
        terminal.value for terminal in local_tool_provider.LocalProviderTerminal
    } == {"not_started", "returned", "raised"}


def _compatibility_provider(case, tmp_path):
    if case == "unknown_tool":
        return make_provider(root=tmp_path), "local:nope", {}
    if case == "permission_off":
        return make_provider(state=DENY, root=tmp_path), "local:fs_list", {"path": "."}
    if case == "approval_once":
        return (
            _probe_provider(
                tmp_path,
                lambda _args: "approved",
                state=ASK,
                approval_callback=lambda _pending: {"probe": "approve_once"},
            ),
            "local:probe",
            {},
        )
    if case == "handler_raised":

        def boom(_args):
            raise RuntimeError("boom")

        return _probe_provider(tmp_path, boom), "local:probe", {}
    return _probe_provider(tmp_path, lambda _args: "ok"), "local:probe", {}


@pytest.mark.parametrize(
    "case",
    [
        "handler_returned",
        "handler_raised",
        "unknown_tool",
        "permission_off",
        "approval_once",
    ],
)
def test_ordinary_invoke_matches_detailed_result_on_fresh_provider(
    tmp_path,
    case,
):
    detailed_provider, tool_id, arguments = _compatibility_provider(case, tmp_path)
    ordinary_provider, ordinary_tool_id, ordinary_arguments = _compatibility_provider(
        case, tmp_path
    )

    detailed = detailed_provider.invoke_detailed(tool_id, copy.deepcopy(arguments))
    ordinary = ordinary_provider.invoke(
        ordinary_tool_id, copy.deepcopy(ordinary_arguments)
    )

    assert ordinary == detailed.result


def test_kill_switch_refuses(tmp_path):
    r = make_provider(root=tmp_path, kill=True).invoke("local:fs_list", {"path": "."})
    assert not r.ok and r.error == LOCAL_KILL_SWITCH_REFUSAL
    assert r.outcome == "blocked"


def test_deny_state_refuses(tmp_path):
    """The Off half of the Qodo #7 split: this is the ONLY shape that may
    claim "set to Off", because it is the only one where the resolver said
    so (a user's card Deny returns `LOCAL_USER_DENY_REFUSAL` instead)."""
    r = make_provider(state=DENY, root=tmp_path).invoke("local:fs_list", {"path": "."})
    assert not r.ok and r.error == LOCAL_DENY_REFUSAL
    assert r.error != LOCAL_USER_DENY_REFUSAL


def test_ask_without_stamp_or_callback_fails_closed(tmp_path):
    r = make_provider(state=ASK, root=tmp_path).invoke("local:fs_list", {"path": "."})
    assert not r.ok and r.error == LOCAL_TIMEOUT_REFUSAL


# -- no_callback_refusal override (phase 4: external MCP serving) ------------


def test_no_callback_refusal_override_replaces_timeout_copy(tmp_path):
    # External MCP clients can never approve, so the composition injects an
    # external-appropriate refusal instead of the Console's timeout copy.
    p = make_provider(state=ASK, root=tmp_path, no_callback_refusal="custom")
    r = p.invoke("local:fs_list", {"path": "."})
    assert not r.ok and r.error == "custom"


def test_no_callback_refusal_default_remains_pinned(tmp_path):
    r = make_provider(state=ASK, root=tmp_path).invoke("local:fs_list", {"path": "."})
    assert not r.ok and r.error == LOCAL_TIMEOUT_REFUSAL


def test_timeout_verdict_keeps_pinned_copy_even_with_override(tmp_path):
    # Only the "no_callback" verdict maps to the override; a real "timeout"
    # verdict ALWAYS keeps the pinned LOCAL_TIMEOUT_REFUSAL.
    p = make_provider(state=ASK, root=tmp_path, no_callback_refusal="custom")
    p.apply_batch_decisions(RUN, {"fs_list": "timeout"})
    r = p.invoke("local:fs_list", {"path": "."})
    assert not r.ok and r.error == LOCAL_TIMEOUT_REFUSAL


def test_ask_with_approve_once_stamp_executes(tmp_path):
    (tmp_path / "a.txt").write_text("a")
    p = make_provider(state=ASK, root=tmp_path)
    p.apply_batch_decisions(RUN, {"fs_list": "approve_once"})
    assert p.invoke("local:fs_list", {"path": "."}).ok


def test_stamps_replace_not_merge(tmp_path):
    p = make_provider(state=ASK, root=tmp_path)
    p.apply_batch_decisions(RUN, {"fs_list": "approve_once"})
    p.apply_batch_decisions(RUN, {})  # next turn cleared first
    r = p.invoke("local:fs_list", {"path": "."})
    assert not r.ok and r.error == LOCAL_TIMEOUT_REFUSAL


def test_pending_gate_for_ask_returns_pending_call(tmp_path):
    p = make_provider(state=ASK, root=tmp_path)
    gate = p.pending_gate_for("fs_list", {"path": "."})
    assert gate is not None
    assert gate.server_key == "local:__local__" and gate.tool_name == "fs_list"
    assert gate.reason == "ask"
    assert p.pending_gate_for("unknown", {}) is None


def test_pending_gate_for_carries_rationale(tmp_path):
    p = make_provider(state=ASK, root=tmp_path)
    row = p.pending_gate_for("fs_list", {"path": "."}, rationale="checking config")
    assert row is not None
    assert row.rationale == "checking config"


def test_stamp_scope_isolates_nested_run(tmp_path):
    p = make_provider(state=ASK, root=tmp_path)
    p.apply_batch_decisions(RUN, {"fs_list": "approve_once"})
    with p.stamp_scope(RUN):
        assert not p.invoke("local:fs_list", {"path": "."}).ok  # child: no stamps
    assert p.invoke("local:fs_list", {"path": "."}).ok  # parent stamps restored


def test_execution_error_becomes_result_string(tmp_path):
    r = make_provider(root=tmp_path).invoke("local:fs_list", {"path": "../escape"})
    assert not r.ok and r.error == "workspace operation failed (invalid_request)"


def test_authority_scope_failure_uses_authority_refusal_not_root_drift(tmp_path):
    class UnavailableAuthority:
        def __enter__(self):
            raise RuntimeError("scratch lease revoked")

        def __exit__(self, exc_type, exc, traceback):
            return False

    provider = make_provider(
        root=tmp_path,
        authority_scope=UnavailableAuthority,
    )

    result = provider.invoke("local:fs_list", {"path": "."})

    assert not result.ok
    assert result.error == LOCAL_AUTHORITY_UNAVAILABLE_REFUSAL


def test_private_root_locator_is_redacted_from_local_tool_errors(tmp_path):
    scratch = tmp_path / "private-scratch"
    scratch.mkdir()
    provider = make_provider(
        root=scratch,
        result_redaction_root=scratch,
    )

    result = provider.invoke("local:fs_list", {"path": "../escape"})

    assert not result.ok
    assert str(scratch) not in result.error
    assert result.error == "workspace operation failed (invalid_request)"


def test_private_root_locator_is_redacted_before_error_length_cap(tmp_path):
    from tldw_chatbook.Agents.local_tool_provider import LocalToolSpec

    private_root = tmp_path / ("PRIVATE_LOCATOR_" + ("x" * 350))

    def fail(_args):
        raise RuntimeError(f"{private_root}/marker.txt")

    provider = make_provider(
        root=tmp_path,
        specs=[
            LocalToolSpec(
                name="fail",
                description="fails with a long private locator",
                parameters={},
                handler=fail,
                exposure=LocalToolExposure.CONSOLE_ONLY,
                approval_effects=(),
            )
        ],
        result_redaction_root=private_root,
    )

    result = provider.invoke("local:fail", {})

    assert not result.ok
    assert "PRIVATE_LOCATOR" not in result.error
    assert result.error == "marker.txt"


# -- session approvals + persistence seams (Task 5) ---------------------------


def test_session_approval_skips_gate_and_executes(tmp_path):
    (tmp_path / "a.txt").write_text("a")
    p = make_provider(state=ASK, root=tmp_path, is_session_approved=lambda hub: True)
    assert p.pending_gate_for("fs_list", {"path": "."}) is None
    assert p.invoke("local:fs_list", {"path": "."}).ok  # no stamp, no callback


def test_approve_session_stamp_persists(tmp_path):
    (tmp_path / "a.txt").write_text("a")
    persisted = []
    p = make_provider(
        state=ASK,
        root=tmp_path,
        persist_approval=lambda hub, decision: persisted.append((hub.name, decision)),
    )
    p.apply_batch_decisions(RUN, {"fs_list": "approve_session"})
    assert p.invoke("local:fs_list", {"path": "."}).ok
    assert persisted == [("fs_list", "approve_session")]


def test_always_allow_stamp_persists(tmp_path):
    (tmp_path / "a.txt").write_text("a")
    persisted = []
    p = make_provider(
        state=ASK,
        root=tmp_path,
        persist_approval=lambda hub, decision: persisted.append((hub.name, decision)),
    )
    p.apply_batch_decisions(RUN, {"fs_list": "always_allow"})
    assert p.invoke("local:fs_list", {"path": "."}).ok
    assert persisted == [("fs_list", "always_allow")]


def test_approve_once_stamp_does_not_persist(tmp_path):
    (tmp_path / "a.txt").write_text("a")
    persisted = []
    p = make_provider(
        state=ASK,
        root=tmp_path,
        persist_approval=lambda hub, decision: persisted.append((hub.name, decision)),
    )
    p.apply_batch_decisions(RUN, {"fs_list": "approve_once"})
    assert p.invoke("local:fs_list", {"path": "."}).ok
    assert persisted == []


def test_callback_approve_session_persists(tmp_path):
    (tmp_path / "a.txt").write_text("a")
    persisted = []
    p = make_provider(
        state=ASK,
        root=tmp_path,
        approval_callback=lambda pending: {"fs_list": "approve_session"},
        persist_approval=lambda hub, decision: persisted.append((hub.name, decision)),
    )
    assert p.invoke("local:fs_list", {"path": "."}).ok
    assert persisted == [("fs_list", "approve_session")]


def test_console_local_callbacks_capture_the_exact_named_profile(tmp_path):
    from types import SimpleNamespace

    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController

    class RecordingService:
        def __init__(self):
            self.calls = []

        def get_kill_switch(self):
            return False

        def gate_tool_test_for_profile(self, hub, profile_id):
            self.calls.append(("gate", hub.server_key, hub.name, profile_id))
            return ASK

        def is_session_approved(self, server_key, tool_name, *, profile_id="default"):
            self.calls.append(("read", server_key, tool_name, profile_id))
            return False

        def approve_for_session(self, server_key, tool_name, *, profile_id="default"):
            self.calls.append(("session", server_key, tool_name, profile_id))

        def set_tool_state(
            self,
            server_key,
            tool_name,
            state,
            *,
            tool,
            profile_id="default",
        ):
            self.calls.append(("persistent", server_key, tool_name, state, profile_id))

        def record_tool_decision(self, *args, **kwargs):
            return None

    service = RecordingService()
    controller = object.__new__(ConsoleChatController)
    bind_app(controller, SimpleNamespace(unified_mcp_service=service))
    context = SimpleNamespace(
        tool_configuration={"local_tools_enabled": True},
        tool_policy_profile_id="research",
        persona_policy_rules=None,
    )

    provider, _review = controller._compose_local_provider(
        turn_context=context, project_root=tmp_path
    )
    hub = provider.hub_tool_for("fs_list")
    provider._resolve_state(hub)
    provider._is_session_approved_safe(hub)
    provider._persist_approval_safe(hub, "approve_session")
    provider._persist_approval_safe(hub, "always_allow")

    assert service.calls == [
        ("gate", "local:__local__", "fs_list", "research"),
        ("read", "local:__local__", "fs_list", "research"),
        ("session", "local:__local__", "fs_list", "research"),
        ("persistent", "local:__local__", "fs_list", "allow", "research"),
    ]


def test_persist_failure_does_not_block_execution(tmp_path):
    (tmp_path / "a.txt").write_text("a")

    def boom(hub, decision):
        raise RuntimeError("store write failed")

    p = make_provider(state=ASK, root=tmp_path, persist_approval=boom)
    p.apply_batch_decisions(RUN, {"fs_list": "always_allow"})
    assert p.invoke("local:fs_list", {"path": "."}).ok


def test_session_approval_read_failure_is_not_approved(tmp_path):
    def boom(hub):
        raise RuntimeError("store read failed")

    p = make_provider(state=ASK, root=tmp_path, is_session_approved=boom)
    # read failure -> still gated, and invoke still fails closed without a stamp
    assert p.pending_gate_for("fs_list", {"path": "."}) is not None
    r = p.invoke("local:fs_list", {"path": "."})
    assert not r.ok and r.error == LOCAL_TIMEOUT_REFUSAL


# -- fail-closed hardening: verdicts, guarded callables, real args ------------


def test_unrecognized_callback_decision_fails_closed(tmp_path):
    """A garbage decision string must refuse, never fall through to execution."""
    p = make_provider(
        state=ASK,
        root=tmp_path,
        approval_callback=lambda pending: {"fs_list": "yolo"},
    )
    r = p.invoke("local:fs_list", {"path": "."})
    # Qodo #7: still fails closed; the string now comes from the approval
    # branch rather than claiming the tool is configured Off.
    assert not r.ok and r.error == LOCAL_USER_DENY_REFUSAL


def test_callback_returning_none_fails_closed(tmp_path):
    p = make_provider(state=ASK, root=tmp_path, approval_callback=lambda pending: None)
    r = p.invoke("local:fs_list", {"path": "."})
    assert not r.ok and r.error == LOCAL_TIMEOUT_REFUSAL


def test_callback_raise_fails_closed(tmp_path):
    def boom(pending):
        raise RuntimeError("ui gone")

    p = make_provider(state=ASK, root=tmp_path, approval_callback=boom)
    r = p.invoke("local:fs_list", {"path": "."})
    assert not r.ok and r.error == LOCAL_TIMEOUT_REFUSAL


def test_resolve_state_raise_fails_closed_everywhere(tmp_path):
    """Fix Round H, Item 1 (PRE-AUTHORIZED CONTRACT CHANGE -- this IS the
    round's own centre, not an incidental drift): this used to assert
    `LOCAL_DENY_REFUSAL` ("blocked by local tool permissions (set to Off)")
    for a RAISING resolver -- a confident, false claim about the tool's
    configuration told to the calling MODEL, indistinguishable from a
    genuine user-configured Off. `_verdict_for()`'s resolver-exception
    branch now returns a distinct "gate_error" verdict, and `invoke()`
    renders it as `LOCAL_GATE_ERROR_REFUSAL` instead -- still fails closed
    (the tool does not run), but says the true thing: the permission
    RESOLVER failed, not that the tool is configured Off."""

    def boom(hub):
        raise RuntimeError("store gone")

    p = make_provider(root=tmp_path, resolve_state=boom)
    # pending_gate_for: fail closed to "let invoke handle it" (never raises)
    assert p.pending_gate_for("fs_list", {"path": "."}) is None
    # invoke: refuses rather than raising onto the worker thread
    r = p.invoke("local:fs_list", {"path": "."})
    assert not r.ok and r.error == LOCAL_GATE_ERROR_REFUSAL
    assert r.error != LOCAL_DENY_REFUSAL


def test_second_resolve_state_raise_in_ask_branch_reports_gate_error_not_timeout(
    tmp_path,
):
    """Fix Round I, Item 5 (PRE-AUTHORIZED, same class of contract change as
    Fix Round H, Item 1 just above): `_verdict_for()`'s "ask" branch calls
    `pending_gate_for()` a SECOND time (now `_resolve_pending_gate()`
    directly) once a stamp/session check comes up empty and an
    `approval_callback` is configured -- this call's own `resolve_state`
    can ALSO raise, distinctly from the top-of-function resolve that
    already succeeded with "ask" moments earlier. Before this fix, that
    second raise was swallowed into a bare `None` indistinguishable from a
    legitimate state flip, and unconditionally rendered "timeout" ->
    `LOCAL_TIMEOUT_REFUSAL` ("... do not retry") -- the single most costly
    false claim to hand an agent for what is, here, a TRANSIENT resolver
    failure that might succeed on the very next call. `resolve_state` below
    succeeds once (the top-of-function resolve, returning "ask") then
    raises on every subsequent call (this branch's own second resolve,
    inside `_resolve_pending_gate()`) -- proving it is specifically THIS
    second call site's failure being tested, not the first one (already
    covered by `test_resolve_state_raise_fails_closed_everywhere` above,
    which raises unconditionally and never reaches this branch at all)."""
    calls = {"n": 0}

    def flaky(hub):
        calls["n"] += 1
        if calls["n"] == 1:
            return ASK
        raise RuntimeError("store gone (transient)")

    p = make_provider(
        root=tmp_path,
        resolve_state=flaky,
        approval_callback=lambda pending: {"fs_list": "approve_once"},
    )
    r = p.invoke("local:fs_list", {"path": "."})
    assert not r.ok and r.error == LOCAL_GATE_ERROR_REFUSAL
    assert r.error != LOCAL_TIMEOUT_REFUSAL
    assert calls["n"] == 2  # top-of-function resolve, then this branch's own


def test_kill_switch_read_failure_fails_closed(tmp_path):
    def boom():
        raise RuntimeError("store gone")

    p = make_provider(root=tmp_path, kill_switch=boom)
    r = p.invoke("local:fs_list", {"path": "."})
    assert not r.ok and r.error == LOCAL_KILL_SWITCH_REFUSAL


def test_callback_receives_real_arguments(tmp_path):
    seen = []

    def callback(pending):
        seen.extend(pending)
        return {"fs_list": "approve_once"}

    p = make_provider(state=ASK, root=tmp_path, approval_callback=callback)
    (tmp_path / "sub").mkdir()
    assert p.invoke("local:fs_list", {"path": "sub"}).ok
    assert len(seen) == 1
    assert seen[0].arguments == {"path": "sub"}  # the approval card shows real args


# -- _fit_result + misc minors ------------------------------------------------


def _big_provider(text, tmp_path):
    from tldw_chatbook.Agents.local_tool_provider import LocalToolSpec

    return LocalToolProvider(
        workspace_root=tmp_path,
        specs=[
            LocalToolSpec(
                name="big",
                description="big",
                parameters={},
                handler=lambda args: text,
                exposure=LocalToolExposure.CONSOLE_ONLY,
                approval_effects=(),
            )
        ],
        resolve_state=lambda hub: ALLOW,
    )


def test_fit_result_truncates_oversize(tmp_path):
    p = _big_provider("x" * 40_000, tmp_path)
    r = p.invoke("local:big", {})
    assert r.ok
    assert r.content.endswith("\n… [truncated]")
    assert len(r.content.encode("utf-8")) <= 32 * 1024 + len(
        "\n… [truncated]".encode("utf-8")
    )
    assert r.content.startswith("x" * 100)


def test_fit_result_multibyte_boundary(tmp_path):
    # 32767 ASCII bytes + one 2-byte codepoint straddling the 32 KiB cut
    p = _big_provider("a" * 32767 + "é" + "tail", tmp_path)
    r = p.invoke("local:big", {})
    assert r.ok  # no UnicodeDecodeError across the boundary
    assert r.content == "a" * 32767 + "\n… [truncated]"


def test_load_schema_without_colon_raises_key_error_not_index_error(tmp_path):
    p = make_provider(root=tmp_path)
    with pytest.raises(KeyError):
        p.load_schema("nocolon")


def test_empty_exception_message_becomes_nonempty_error(tmp_path):
    from tldw_chatbook.Agents.local_tool_provider import LocalToolSpec

    def boom(args):
        raise ValueError()

    p = LocalToolProvider(
        workspace_root=tmp_path,
        specs=[
            LocalToolSpec(
                name="boom",
                description="b",
                parameters={},
                handler=boom,
                exposure=LocalToolExposure.CONSOLE_ONLY,
                approval_effects=(),
            )
        ],
        resolve_state=lambda hub: ALLOW,
    )
    r = p.invoke("local:boom", {})
    assert not r.ok and r.error and "ValueError" in r.error


def test_pending_gate_for_accepts_prefixed_and_bare_names(tmp_path):
    p = make_provider(state=ASK, root=tmp_path)
    bare = p.pending_gate_for("fs_list", {"path": "."})
    prefixed = p.pending_gate_for("local:fs_list", {"path": "."})
    assert bare is not None and prefixed is not None
    assert bare.llm_name == prefixed.llm_name == "fs_list"
    assert p.pending_gate_for("local:unknown", {}) is None


# -- audit recording seam (record_decision) ------------------------------------
#
# MCP parity (mcp_tool_provider.py): `record_tool_decision` is called ONLY for
# decisions that never executed -- "denied" (kill switch, deny state, no
# callback, deny/unrecognized verdict) and "denied-timeout" (timeout verdict).
# Successful executions are recorded service-side by execute_hub_tool, which
# the local provider has no analogue for, so this seam records refusals only.


def _recording_provider(tmp_path, **kwargs):
    recorded = []
    p = make_provider(
        root=tmp_path,
        record_decision=lambda hub, decision: recorded.append((hub, decision)),
        **kwargs,
    )
    return p, recorded


# -- task-32280 fix round: one refusal token per REFUSER ----------------------
#
# Once Audit renders the bare "denied" token as "Denied by you", every
# producer that writes it for a refusal the user did not make is a lie in
# the log. This provider already knew the difference -- `_verdict_for()`
# returns a `refusal_reason` (PERMISSION_OFF / APPROVAL_REFUSED /
# PERMISSION_UNRESOLVED / APPROVAL_TIMEOUT) -- it just threw that fact away
# at the recording call. These pin that it no longer does.


def _raising_state(_hub):
    raise RuntimeError("store gone")


@pytest.mark.parametrize(
    ("kwargs", "stamp", "decision", "refusal"),
    [
        pytest.param(
            {"kill": True},
            None,
            "denied-killswitch",
            LOCAL_KILL_SWITCH_REFUSAL,
            id="kill-switch",
        ),
        pytest.param(
            {"state": DENY},
            None,
            "denied-policy",
            LOCAL_DENY_REFUSAL,
            id="permissions-off",
        ),
        pytest.param(
            {"resolve_state": _raising_state},
            None,
            "denied-unresolved",
            LOCAL_GATE_ERROR_REFUSAL,
            id="gate-error",
        ),
        pytest.param(
            # lane B (Qodo #2597 #7): a user Deny now carries its own text so the
            # transcript can say "denied by you"; the audit decision is unchanged.
            {"state": ASK},
            "deny",
            "denied",
            LOCAL_USER_DENY_REFUSAL,
            id="user-deny",
        ),
        pytest.param(
            {"state": ASK},
            "timeout",
            "denied-timeout",
            LOCAL_TIMEOUT_REFUSAL,
            id="timeout",
        ),
    ],
)
def test_each_refuser_records_its_own_decision(
    tmp_path, kwargs, stamp, decision, refusal
):
    p, recorded = _recording_provider(tmp_path, **kwargs)
    if stamp is not None:
        p.apply_batch_decisions(RUN, {"fs_list": stamp})

    r = p.invoke("local:fs_list", {"path": "."})

    assert not r.ok and r.error == refusal
    assert [(h.name, d) for h, d in recorded] == [("fs_list", decision)]


def test_deny_state_records_denied(tmp_path):
    p, recorded = _recording_provider(tmp_path, state=DENY)
    r = p.invoke("local:fs_list", {"path": "."})
    assert not r.ok and r.error == LOCAL_DENY_REFUSAL
    # task-32280 fix round: a configured Off is not a person saying no.
    assert [(h.name, d) for h, d in recorded] == [("fs_list", "denied-policy")]
    assert recorded[0][0].server_key == "local:__local__"


def test_kill_switch_records_denied(tmp_path):
    p, recorded = _recording_provider(tmp_path, kill=True)
    r = p.invoke("local:fs_list", {"path": "."})
    assert not r.ok and r.error == LOCAL_KILL_SWITCH_REFUSAL
    # task-32280 fix round: the switch refused, not the user and not a
    # per-tool permission -- the row should point at the switch.
    assert [(h.name, d) for h, d in recorded] == [("fs_list", "denied-killswitch")]


def test_timeout_stamp_records_denied_timeout(tmp_path):
    p, recorded = _recording_provider(tmp_path, state=ASK)
    p.apply_batch_decisions(RUN, {"fs_list": "timeout"})
    r = p.invoke("local:fs_list", {"path": "."})
    assert not r.ok and r.error == LOCAL_TIMEOUT_REFUSAL
    assert [(h.name, d) for h, d in recorded] == [("fs_list", "denied-timeout")]


def test_ask_without_callback_records_denied_timeout(tmp_path):
    # no_callback fails closed to the timeout refusal (pinned copy, spec §3.3),
    # so the recorded decision matches the refusal the model actually saw.
    p, recorded = _recording_provider(tmp_path, state=ASK)
    r = p.invoke("local:fs_list", {"path": "."})
    assert not r.ok and r.error == LOCAL_TIMEOUT_REFUSAL
    assert [(h.name, d) for h, d in recorded] == [("fs_list", "denied-timeout")]


def test_deny_stamp_records_denied(tmp_path):
    p, recorded = _recording_provider(tmp_path, state=ASK)
    p.apply_batch_decisions(RUN, {"fs_list": "deny"})
    r = p.invoke("local:fs_list", {"path": "."})
    assert not r.ok and r.error == LOCAL_USER_DENY_REFUSAL
    # Qodo #7: the model-facing TEXT split; the AUDIT token did not. A user
    # Deny on a local tool still records "denied" -- the Audit log's
    # vocabulary is this seam's own and must not follow the copy change.
    assert [(h.name, d) for h, d in recorded] == [("fs_list", "denied")]


def test_allow_execution_records_nothing(tmp_path):
    (tmp_path / "a.txt").write_text("a")
    p, recorded = _recording_provider(tmp_path)
    assert p.invoke("local:fs_list", {"path": "."}).ok
    assert recorded == []


def test_unknown_tool_records_nothing(tmp_path):
    p, recorded = _recording_provider(tmp_path)
    r = p.invoke("local:nope", {})
    assert not r.ok and "Unknown local tool" in r.error
    assert recorded == []


def test_record_decision_none_means_no_recording(tmp_path):
    # Seam is optional; refusal paths must work unchanged without it.
    p = make_provider(state=DENY, root=tmp_path)
    r = p.invoke("local:fs_list", {"path": "."})
    assert not r.ok and r.error == LOCAL_DENY_REFUSAL


def test_record_decision_raise_does_not_break_invoke(tmp_path):
    def boom(hub, decision):
        raise RuntimeError("audit store down")

    p = make_provider(state=DENY, root=tmp_path, record_decision=boom)
    r = p.invoke("local:fs_list", {"path": "."})
    assert not r.ok and r.error == LOCAL_DENY_REFUSAL


# -- web_fetch / web_search specs (phase 3a) ------------------------------------


def test_web_fetch_spec_schema(tmp_path):
    p = make_provider(root=tmp_path)
    schema = p.load_schema("local:web_fetch")
    assert schema.parameters["required"] == ["url"]
    props = schema.parameters["properties"]
    assert props["url"]["type"] == "string"
    assert props["max_bytes"]["type"] == "integer"
    assert "max_bytes" not in schema.parameters["required"]
    # network-classed: default ask comes from the global permission default,
    # so no risk tags.
    assert p.hub_tool_for("web_fetch").tags == ()


def test_web_search_spec_schema(tmp_path):
    p = make_provider(root=tmp_path)
    schema = p.load_schema("local:web_search")
    assert schema.parameters["required"] == ["query"]
    props = schema.parameters["properties"]
    assert props["query"]["type"] == "string"
    assert "duckduckgo" in props["search_engine"]["enum"]
    for engine in ("exa", "serper", "yandex"):
        assert engine in props["search_engine"]["enum"]
    assert props["result_count"]["type"] == "integer"
    assert p.hub_tool_for("web_search").tags == ()


def test_web_crawl_spec_schema(tmp_path):
    p = make_provider(root=tmp_path)
    schema = p.load_schema("local:web_crawl")
    assert schema.parameters["required"] == ["url"]
    props = schema.parameters["properties"]
    assert props["url"]["type"] == "string"
    assert props["max_pages"]["type"] == "integer"
    assert props["max_depth"]["type"] == "integer"
    assert props["sitemap_url"]["type"] == "string"
    for optional in ("max_pages", "max_depth", "sitemap_url"):
        assert optional not in schema.parameters["required"]
    # network-classed: default ask comes from the global permission default.
    assert p.hub_tool_for("web_crawl").tags == ()


def test_web_crawl_description_states_contract(tmp_path):
    p = make_provider(root=tmp_path)
    desc = p.hub_tool_for("web_crawl").description
    assert "web_fetch" in desc  # points the model at the follow-up tool
    assert "sitemap_url" in desc
    assert "max_depth" in desc  # documents the sitemap-mode exception


def test_web_fetch_description_mentions_pdf(tmp_path):
    p = make_provider(root=tmp_path)
    assert "PDF" in p.hub_tool_for("web_fetch").description


def _fake_search_payload(count, snippet_len=50, snippet_char="x"):
    # The REAL shape from process_web_search_results (WebSearch_APIs.py:1632+):
    # body text under top-level "content"; "snippet" only inside "metadata".
    body = lambda i: f"snippet {i} " + (snippet_char * snippet_len)
    return {
        "results": [
            {
                "title": f"Result {i}",
                "url": f"https://example.com/{i}",
                "content": body(i),
                "metadata": {"snippet": body(i)},
            }
            for i in range(1, count + 1)
        ]
    }


def test_web_search_handler_renders_real_result_shape(tmp_path, monkeypatch):
    """Real perform_websearch items carry body text under 'content' (snippet
    lives in metadata); the rendered text must contain it, not the fallback."""
    monkeypatch.setattr(
        "tldw_chatbook.Web_Scraping.WebSearch_APIs.perform_websearch",
        lambda **kwargs: _fake_search_payload(count=1),
    )
    p = make_provider(root=tmp_path)
    r = p.invoke("local:web_search", {"query": "python"})
    assert r.ok
    assert "snippet 1" in r.content
    assert "No description available" not in r.content


def test_web_search_handler_wires_legacy_defaults_and_bounds_results(
    tmp_path, monkeypatch
):
    seen = {}

    def fake_perform_websearch(**kwargs):
        seen.update(kwargs)
        return _fake_search_payload(count=3, snippet_len=10_000)

    monkeypatch.setattr(
        "tldw_chatbook.Web_Scraping.WebSearch_APIs.perform_websearch",
        fake_perform_websearch,
    )
    p = make_provider(root=tmp_path)
    r = p.invoke("local:web_search", {"query": "python"})
    assert r.ok
    # With no saved preference, use the shared application fallback.
    assert seen["search_engine"] == "duckduckgo"
    assert seen["search_query"] == "python"
    assert seen["content_country"] == "US"
    assert seen["search_lang"] == "en"
    assert seen["output_lang"] == "en"
    assert seen["result_count"] == 5
    assert seen["safesearch"] == "moderate"
    # each result block bounded to ~4 KiB BYTES (provider fit is byte-based)
    body, backend_note = r.content.rsplit("\n\n", 1)
    assert "Engine: duckduckgo (application default)" == backend_note
    blocks = [b for b in body.split("\n\n") if b.strip()]
    assert len(blocks) == 3
    for block in blocks:
        assert len(block.encode("utf-8")) <= 4 * 1024 + len(
            "… [truncated]".encode("utf-8")
        )
    assert "… [truncated]" in r.content


def test_web_search_handler_bounds_multibyte_results_by_bytes(tmp_path, monkeypatch):
    """CJK snippets are 3 bytes/char: a char-based cap would blow past the
    byte budget; the per-result bound must hold on encoded bytes."""
    monkeypatch.setattr(
        "tldw_chatbook.Web_Scraping.WebSearch_APIs.perform_websearch",
        lambda **kwargs: _fake_search_payload(
            count=2, snippet_len=3000, snippet_char="漢"
        ),
    )
    p = make_provider(root=tmp_path)
    r = p.invoke("local:web_search", {"query": "python"})
    assert r.ok
    body, _ = r.content.rsplit("\n\n", 1)
    blocks = [b for b in body.split("\n\n") if b.strip()]
    assert len(blocks) == 2
    for block in blocks:
        assert len(block.encode("utf-8")) <= 4 * 1024 + len(
            "… [truncated]".encode("utf-8")
        )
    assert "… [truncated]" in r.content


def test_web_search_handler_enforces_total_cap(tmp_path, monkeypatch):
    # 10 results x ~4 KiB each would exceed the total cap without bounding.
    monkeypatch.setattr(
        "tldw_chatbook.Web_Scraping.WebSearch_APIs.perform_websearch",
        lambda **kwargs: _fake_search_payload(count=10, snippet_len=10_000),
    )
    p = make_provider(root=tmp_path)
    r = p.invoke("local:web_search", {"query": "python", "result_count": 10})
    assert r.ok
    assert "omitted" in r.content
    # byte-exact: the provider's 32 KiB byte fit never triggers
    assert len(r.content.encode("utf-8")) <= 24 * 1024 + 128  # cap + omitted marker


def test_web_search_handler_enforces_total_cap_with_multibyte(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "tldw_chatbook.Web_Scraping.WebSearch_APIs.perform_websearch",
        lambda **kwargs: _fake_search_payload(
            count=10, snippet_len=10_000, snippet_char="漢"
        ),
    )
    p = make_provider(root=tmp_path)
    r = p.invoke("local:web_search", {"query": "python", "result_count": 10})
    assert r.ok
    assert len(r.content.encode("utf-8")) <= 24 * 1024 + 128


def test_web_search_backend_error_is_a_failed_tool_outcome(tmp_path, monkeypatch):
    def boom(**kwargs):
        raise RuntimeError("backend exploded")

    monkeypatch.setattr(
        "tldw_chatbook.Web_Scraping.WebSearch_APIs.perform_websearch", boom
    )
    p = make_provider(root=tmp_path)
    r = p.invoke("local:web_search", {"query": "python"})
    assert not r.ok
    assert r.outcome is None  # ordinary failure, not a permission refusal
    assert "backend exploded" in r.error
    assert "Stop repeating" in r.error
    assert "configure" in r.error


def test_web_search_response_error_keys_surface_as_failure(tmp_path, monkeypatch):
    """A well-formed envelope carrying error/processing_error reports THAT
    reason, not the generic 'unexpected response format'."""
    monkeypatch.setattr(
        "tldw_chatbook.Web_Scraping.WebSearch_APIs.perform_websearch",
        lambda **kwargs: {
            "results": [],
            "error": "engine quota exhausted",
            "processing_error": None,
        },
    )
    p = make_provider(root=tmp_path)
    r = p.invoke("local:web_search", {"query": "python"})
    assert not r.ok
    assert "engine quota exhausted" in r.error

    monkeypatch.setattr(
        "tldw_chatbook.Web_Scraping.WebSearch_APIs.perform_websearch",
        lambda **kwargs: {
            "results": [],
            "error": None,
            "processing_error": "Error processing search results: boom",
        },
    )
    r = p.invoke("local:web_search", {"query": "python"})
    assert not r.ok
    assert "Error processing search results: boom" in r.error


@pytest.mark.parametrize(
    "payload", ["not a dict", {}, {"results": None}, {"results": [None]}]
)
def test_web_search_malformed_response_is_a_failed_tool_outcome(
    tmp_path, monkeypatch, payload
):
    monkeypatch.setattr(
        "tldw_chatbook.Web_Scraping.WebSearch_APIs.perform_websearch",
        lambda **kwargs: payload,
    )
    r = make_provider(root=tmp_path).invoke("local:web_search", {"query": "python"})
    assert not r.ok
    assert "unexpected response format" in r.error


def test_web_search_confirmed_empty_is_successful(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "tldw_chatbook.Web_Scraping.WebSearch_APIs.perform_websearch",
        lambda **kwargs: {"results": []},
    )
    r = make_provider(root=tmp_path).invoke("local:web_search", {"query": "no matches"})
    assert r.ok
    assert r.content.startswith("No results found for")


def test_web_search_duckduckgo_challenge_reaches_provider_as_failure(
    tmp_path, monkeypatch
):
    pytest.importorskip("lxml")
    import requests

    response = requests.Response()
    response.status_code = 202
    response._content = (
        b'<html><form id="challenge-form" action="/anomaly.js"></form></html>'
    )
    monkeypatch.setattr(requests, "post", lambda *args, **kwargs: response)
    r = make_provider(root=tmp_path).invoke("local:web_search", {"query": "python"})
    assert not r.ok
    assert r.outcome is None
    assert "challenge" in r.error
    assert "Stop repeating" in r.error


def test_web_search_non_string_engine_fails_before_dispatch(tmp_path, monkeypatch):
    seen = {}

    def fake_perform_websearch(**kwargs):
        seen.update(kwargs)
        return _fake_search_payload(count=1)

    monkeypatch.setattr(
        "tldw_chatbook.Web_Scraping.WebSearch_APIs.perform_websearch",
        fake_perform_websearch,
    )
    p = make_provider(root=tmp_path)
    r = p.invoke("local:web_search", {"query": "python", "search_engine": 123})
    assert not r.ok and "invalid-args" in r.error
    assert seen == {}


# -- stable session task operations (TASK-13216 Task 4) ----------------------

TODO_TOOL_NAMES = ("todo_create", "todo_update", "todo_get", "todo_list")
_TASK_RESULT_LIMIT = 32 * 1024


class _IntSubclass(int):
    pass


class _DictSubclass(dict):
    pass


def _task_schemas(provider):
    return {
        name: provider.load_schema(f"local:{name}").parameters
        for name in TODO_TOOL_NAMES
    }


def _assert_compact_json(result, expected):
    assert result.ok
    assert result.content == json.dumps(
        expected,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    assert json.loads(result.content) == expected
    assert len(result.content.encode("utf-8")) <= _TASK_RESULT_LIMIT


def test_todo_tools_are_conditional_ordered_and_todo_write_is_removed(tmp_path):
    without = make_provider(root=tmp_path)
    without_names = [entry.name for entry in without.list_catalog()]
    assert not ({*TODO_TOOL_NAMES, "todo_write"} & set(without_names))

    with_store = make_provider(root=tmp_path, todo_store=SessionTodoStore())
    task_entries = [
        entry.name
        for entry in with_store.list_catalog()
        if entry.name.startswith("todo_")
    ]
    assert task_entries == list(TODO_TOOL_NAMES)
    assert "todo_write" not in [entry.name for entry in with_store.list_catalog()]
    assert [with_store.hub_tool_for(name).tags for name in TODO_TOOL_NAMES] == [
        ("mutates",),
        ("mutates",),
        (),
        (),
    ]


@pytest.mark.bootstrap_profile
def test_todo_tool_schemas_pin_exact_keys_bounds_and_mutation_shape(tmp_path):
    schemas = _task_schemas(make_provider(root=tmp_path, todo_store=SessionTodoStore()))
    for schema in schemas.values():
        Draft202012Validator.check_schema(schema)
        assert schema["type"] == "object"
        assert schema["additionalProperties"] is False

    assert {name: schema["required"] for name, schema in schemas.items()} == {
        "todo_create": ["content"],
        "todo_update": ["id", "expected_version"],
        "todo_get": ["id"],
        "todo_list": [],
    }
    assert set(schemas["todo_create"]["properties"]) == {
        "content",
        "activeForm",
    }
    assert set(schemas["todo_update"]["properties"]) == {
        "id",
        "expected_version",
        "content",
        "status",
        "activeForm",
    }
    assert set(schemas["todo_get"]["properties"]) == {"id"}
    assert set(schemas["todo_list"]["properties"]) == {"cursor"}

    create_props = schemas["todo_create"]["properties"]
    assert create_props["content"]["type"] == "string"
    assert create_props["content"]["maxLength"] == MAX_TODO_CONTENT_CHARS
    assert create_props["activeForm"]["type"] == "string"
    assert create_props["activeForm"]["maxLength"] == MAX_TODO_CONTENT_CHARS

    update = schemas["todo_update"]
    update_props = update["properties"]
    assert update_props["content"]["maxLength"] == MAX_TODO_CONTENT_CHARS
    assert update_props["activeForm"]["type"] == ["string", "null"]
    assert update_props["activeForm"]["maxLength"] == MAX_TODO_CONTENT_CHARS
    assert update_props["status"]["enum"] == [*TODO_STATUSES, "deleted"]
    # TASK-33621.1: the change/delete rules are not top-level combinators
    # (OpenAI and Anthropic refuse those, failing every Console send); the
    # handler enforces them -- see test_todo_raw_boundary_failures_*.
    assert not {"anyOf", "oneOf", "allOf", "not", "if"} & set(update)

    version_schema = update_props["expected_version"]
    assert version_schema == {
        "type": "integer",
        "minimum": 1,
        "maximum": MAX_TODO_NUMBER,
    }
    id_schemas = [
        update_props["id"],
        schemas["todo_get"]["properties"]["id"],
        schemas["todo_list"]["properties"]["cursor"],
    ]
    assert all(item == id_schemas[0] for item in id_schemas)
    assert id_schemas[0]["type"] == "string"
    assert "pattern" in id_schemas[0]

    valid_calls = {
        "todo_create": {"content": "x"},
        "todo_update": {
            "id": str(MAX_TODO_NUMBER),
            "expected_version": MAX_TODO_NUMBER,
            "content": "x",
        },
        "todo_get": {"id": str(MAX_TODO_NUMBER)},
        "todo_list": {"cursor": str(MAX_TODO_NUMBER)},
    }
    for name, args in valid_calls.items():
        validator = Draft202012Validator(schemas[name])
        assert validator.is_valid(args), name
        assert not validator.is_valid({**args, "private": "do-not-reflect"}), name

    one_over_text = str(MAX_TODO_NUMBER + 1)
    assert not Draft202012Validator(schemas["todo_get"]).is_valid({"id": one_over_text})
    assert not Draft202012Validator(schemas["todo_list"]).is_valid(
        {"cursor": one_over_text}
    )
    assert not Draft202012Validator(schemas["todo_update"]).is_valid(
        {"id": "1", "expected_version": MAX_TODO_NUMBER + 1, "content": "x"}
    )


def test_todo_status_schema_uses_the_store_status_source_of_truth(
    monkeypatch, tmp_path
):
    import tldw_chatbook.Agents.local_tool_provider as provider_module

    patched_statuses = ("completed", "pending", "in_progress")
    monkeypatch.setattr(provider_module, "TODO_STATUSES", patched_statuses)
    schemas = _task_schemas(make_provider(root=tmp_path, todo_store=SessionTodoStore()))

    assert not hasattr(provider_module, "_TODO_STATUSES")
    assert schemas["todo_update"]["properties"]["status"]["enum"] == [
        *patched_statuses,
        "deleted",
    ]


def test_todo_id_and_cursor_schemas_enforce_the_complete_canonical_domain(tmp_path):
    schemas = _task_schemas(make_provider(root=tmp_path, todo_store=SessionTodoStore()))
    id_schemas = {
        "todo_update.id": schemas["todo_update"]["properties"]["id"],
        "todo_get.id": schemas["todo_get"]["properties"]["id"],
        "todo_list.cursor": schemas["todo_list"]["properties"]["cursor"],
    }
    accepted = (
        "1",
        "42",
        str(MAX_TODO_NUMBER - 1),
        str(MAX_TODO_NUMBER),
    )
    rejected = (
        "0",
        "01",
        "+1",
        "-1",
        1,
        str(MAX_TODO_NUMBER + 1),
        "9" * 100_000,
    )

    for label, schema in id_schemas.items():
        validator = Draft202012Validator(schema)
        for value in accepted:
            assert validator.is_valid(value), f"{label} rejected {value!r}"
        for value in rejected:
            assert not validator.is_valid(value), f"{label} accepted {value!r}"


def test_todo_content_schemas_are_nonblank_without_restricting_active_form(tmp_path):
    schemas = _task_schemas(make_provider(root=tmp_path, todo_store=SessionTodoStore()))
    create_content = schemas["todo_create"]["properties"]["content"]
    update_content = schemas["todo_update"]["properties"]["content"]
    assert create_content["minLength"] == 1
    assert update_content["minLength"] == 1
    assert create_content["pattern"] == r"\S"
    assert update_content["pattern"] == r"\S"

    for schema in (create_content, update_content):
        validator = Draft202012Validator(schema)
        for content in ("task", "雪", "\n  café task\n"):
            assert validator.is_valid(content)
        for content in ("", " ", " \t\r\n\f\v"):
            assert not validator.is_valid(content)

    create_active_form = schemas["todo_create"]["properties"]["activeForm"]
    update_active_form = schemas["todo_update"]["properties"]["activeForm"]
    assert Draft202012Validator(create_active_form).is_valid("")
    assert Draft202012Validator(update_active_form).is_valid("")
    assert Draft202012Validator(update_active_form).is_valid(None)


@pytest.mark.bootstrap_profile
def test_todo_update_delete_rule_is_enforced_by_the_handler_not_the_schema(tmp_path):
    # TASK-33621.1: 'status "deleted" must be the only change' used to be a
    # top-level allOf in this schema. OpenAI and Anthropic refuse top-level
    # combinators (every default Console send failed with HTTP 400), so the
    # schema is flat now and the handler refuses the call, naming the rule.
    store = SessionTodoStore()
    store.create(content="keep")
    provider = make_provider(root=tmp_path, todo_store=store)
    validator = Draft202012Validator(_task_schemas(provider)["todo_update"])
    base = {"id": "1", "expected_version": 1}

    assert validator.is_valid({**base, "status": "deleted"})
    assert validator.is_valid({**base, "content": "task"})
    assert validator.is_valid({**base, "activeForm": None})
    assert validator.is_valid({**base, "status": "completed", "content": "task"})

    before = store.export_snapshot()
    for extra in ({"content": "private"}, {"activeForm": None}):
        args = {**base, "status": "deleted", **extra}
        assert validator.is_valid(args), args  # the schema no longer says no...

        result = provider.invoke("local:todo_update", args)

        assert not result.ok, args  # ...the handler does, and names the rule
        assert result.error == f"rule: {TODO_UPDATE_DELETE_RULE}"
        assert "private" not in result.error
        assert store.export_snapshot() == before


@pytest.mark.parametrize(
    ("tool_name", "args", "expected_error"),
    [
        pytest.param(
            "todo_create",
            _DictSubclass(content="x"),
            "arguments must be an object",
            id="dict-subclass",
        ),
        pytest.param(
            "todo_create",
            UserDict({"content": "x"}),
            "arguments must be an object",
            id="exact-built-in-dict",
        ),
        pytest.param(
            "todo_create",
            {},
            "required task arguments are missing",
            id="create-missing-content",
        ),
        pytest.param(
            "todo_create",
            {"content": "x", "private": "credential=/private/secret"},
            "arguments contain unknown properties",
            id="create-unknown",
        ),
        pytest.param(
            "todo_create",
            {"content": "x", "id": "9"},
            "arguments contain unknown properties",
            id="create-caller-id",
        ),
        pytest.param(
            "todo_create",
            {"content": "x", "version": 9},
            "arguments contain unknown properties",
            id="create-caller-version",
        ),
        pytest.param(
            "todo_create",
            {"content": "x", "status": "completed"},
            "arguments contain unknown properties",
            id="create-caller-status",
        ),
        pytest.param(
            "todo_create",
            {"content": "x", "activeForm": None},
            "activeForm must be a string",
            id="create-null-active-form",
        ),
        pytest.param(
            "todo_create",
            {"content": "bad\ud800"},
            "content must be valid UTF-8",
            id="create-lone-surrogate-content",
        ),
        pytest.param(
            "todo_create",
            {"content": "x", "activeForm": "bad\udfff"},
            "activeForm must be valid UTF-8",
            id="create-lone-surrogate-active-form",
        ),
        pytest.param(
            "todo_update",
            {"expected_version": 1, "content": "x"},
            "required task arguments are missing",
            id="update-missing-id",
        ),
        pytest.param(
            "todo_update",
            {"id": "1", "content": "x"},
            "required task arguments are missing",
            id="update-missing-version",
        ),
        pytest.param(
            "todo_update",
            {"id": "1", "expected_version": 1, "version": 2, "content": "x"},
            "arguments contain unknown properties",
            id="update-unknown-version",
        ),
        pytest.param(
            "todo_update",
            {"id": "1", "expected_version": True, "content": "x"},
            "invalid expected_version",
            id="update-bool-version",
        ),
        pytest.param(
            "todo_update",
            {"id": "1", "expected_version": _IntSubclass(1), "content": "x"},
            "invalid expected_version",
            id="update-int-subclass-version",
        ),
        pytest.param(
            "todo_update",
            {"id": "1", "expected_version": MAX_TODO_NUMBER + 1, "content": "x"},
            "invalid expected_version",
            id="update-version-one-over",
        ),
        pytest.param(
            "todo_update",
            {"id": "1", "expected_version": 1 << 400_000, "content": "x"},
            "invalid expected_version",
            id="update-huge-version",
        ),
        pytest.param(
            "todo_update",
            {"id": 1, "expected_version": 1, "content": "x"},
            "invalid task id",
            id="update-integer-id",
        ),
        *[
            pytest.param(
                "todo_update",
                {"id": bad_id, "expected_version": 1, "content": "x"},
                "invalid task id",
                id=f"update-bad-id-{label}",
            )
            for label, bad_id in (
                ("zero", "0"),
                ("leading-zero", "01"),
                ("signed", "+1"),
                ("one-over", str(MAX_TODO_NUMBER + 1)),
                ("huge", "9" * 100_000),
            )
        ],
        pytest.param(
            "todo_update",
            {"id": "1", "expected_version": 1},
            "rule: provide at least one of content, status, or activeForm",
            id="update-empty",
        ),
        pytest.param(
            "todo_update",
            {"id": "1", "expected_version": 1, "status": "deleted", "content": "x"},
            'rule: status "deleted" must be the only change, so omit content and activeForm',
            id="update-delete-plus-content",
        ),
        pytest.param(
            "todo_update",
            {"id": "1", "expected_version": 1, "content": "bad\ud800"},
            "content must be valid UTF-8",
            id="update-lone-surrogate",
        ),
        pytest.param(
            "todo_get",
            {},
            "required task arguments are missing",
            id="get-missing-id",
        ),
        pytest.param(
            "todo_get",
            {"id": "1", "private": "secret"},
            "arguments contain unknown properties",
            id="get-unknown",
        ),
        pytest.param(
            "todo_list",
            {"private": "secret"},
            "arguments contain unknown properties",
            id="list-unknown",
        ),
        pytest.param(
            "todo_list",
            {"cursor": 1},
            "invalid task id",
            id="list-integer-cursor",
        ),
        *[
            pytest.param(
                "todo_list",
                {"cursor": bad_cursor},
                "invalid task id",
                id=f"list-bad-cursor-{label}",
            )
            for label, bad_cursor in (
                ("zero", "0"),
                ("leading-zero", "01"),
                ("signed", "-1"),
                ("one-over", str(MAX_TODO_NUMBER + 1)),
                ("huge", "8" * 100_000),
            )
        ],
    ],
)
@pytest.mark.bootstrap_profile
def test_todo_raw_boundary_failures_are_fixed_private_and_atomic(
    tmp_path, tool_name, args, expected_error
):
    store = SessionTodoStore()
    store.create(content="keep")
    callbacks = []
    provider = make_provider(
        root=tmp_path,
        todo_store=store,
        on_todo_change=lambda tasks: callbacks.append(tasks),
    )
    before = store.export_snapshot()

    result = provider.invoke(f"local:{tool_name}", args)

    assert not result.ok
    assert result.error == expected_error
    assert len(result.error) <= 300
    assert "credential" not in result.error
    assert "private" not in result.error
    assert "secret" not in result.error
    assert store.export_snapshot() == before
    assert callbacks == []


def test_todo_create_get_list_update_and_delete_return_exact_compact_json(tmp_path):
    callbacks = []
    store = SessionTodoStore()
    provider = make_provider(
        root=tmp_path,
        todo_store=store,
        on_todo_change=lambda tasks: callbacks.append(tasks),
    )

    created = {
        "id": "1",
        "version": 1,
        "content": "café",
        "status": "pending",
        "activeForm": "working",
    }
    _assert_compact_json(
        provider.invoke(
            "local:todo_create",
            {"content": "café", "activeForm": "working"},
        ),
        created,
    )
    assert "é" in provider.invoke("local:todo_get", {"id": "1"}).content
    _assert_compact_json(provider.invoke("local:todo_get", {"id": "1"}), created)
    _assert_compact_json(
        provider.invoke("local:todo_list", {}),
        {"tasks": [created], "next_cursor": None},
    )
    assert len(callbacks) == 1  # get/list are read-only

    same_value = dict(created, version=2)
    _assert_compact_json(
        provider.invoke(
            "local:todo_update",
            {"id": "1", "expected_version": 1, "content": "café"},
        ),
        same_value,
    )
    without_active_form = {
        "id": "1",
        "version": 3,
        "content": "café",
        "status": "pending",
    }
    _assert_compact_json(
        provider.invoke(
            "local:todo_update",
            {"id": "1", "expected_version": 2, "activeForm": None},
        ),
        without_active_form,
    )
    completed = dict(without_active_form, version=4, status="completed")
    _assert_compact_json(
        provider.invoke(
            "local:todo_update",
            {"id": "1", "expected_version": 3, "status": "completed"},
        ),
        completed,
    )
    _assert_compact_json(
        provider.invoke(
            "local:todo_update",
            {"id": "1", "expected_version": 4, "status": "deleted"},
        ),
        {"id": "1", "deleted": True, "version": 5},
    )
    assert len(callbacks) == 5
    missing = provider.invoke("local:todo_get", {"id": "1"})
    assert not missing.ok and missing.error == "task not found"
    _assert_compact_json(
        provider.invoke("local:todo_list", {}),
        {"tasks": [], "next_cursor": None},
    )


def test_todo_conflicts_invariants_capacity_and_exhaustion_propagate(tmp_path):
    store = SessionTodoStore()
    callbacks = []
    provider = make_provider(
        root=tmp_path,
        todo_store=store,
        on_todo_change=lambda tasks: callbacks.append(tasks),
    )
    provider.invoke("todo_create", {"content": "a"})
    provider.invoke("todo_create", {"content": "b"})
    winner = provider.invoke(
        "todo_update", {"id": "1", "expected_version": 1, "status": "in_progress"}
    )
    assert winner.ok

    before_callbacks = len(callbacks)
    stale = provider.invoke(
        "todo_update", {"id": "1", "expected_version": 1, "status": "completed"}
    )
    assert not stale.ok
    assert stale.error == "task version conflict; use todo_get and retry"
    second_active = provider.invoke(
        "todo_update", {"id": "2", "expected_version": 1, "status": "in_progress"}
    )
    assert not second_active.ok
    assert second_active.error == "another task is already in_progress"
    assert len(callbacks) == before_callbacks
    assert store.get("1")["status"] == "in_progress"
    assert store.get("2")["status"] == "pending"

    full_store = SessionTodoStore()
    for number in range(MAX_TODO_ITEMS):
        full_store.create(content=f"task {number}")
    full_callbacks = []
    full_provider = make_provider(
        root=tmp_path,
        todo_store=full_store,
        on_todo_change=lambda tasks: full_callbacks.append(tasks),
    )
    full = full_provider.invoke("todo_create", {"content": "one too many"})
    assert not full.ok and full.error == "task limit reached"
    assert full_callbacks == []

    terminal_store = SessionTodoStore.from_snapshot(
        {"next_id": MAX_TODO_NUMBER, "tasks": []}
    )
    terminal_callbacks = []
    terminal_provider = make_provider(
        root=tmp_path,
        todo_store=terminal_store,
        on_todo_change=lambda tasks: terminal_callbacks.append(tasks),
    )
    final = terminal_provider.invoke("todo_create", {"content": "last id"})
    assert final.ok and json.loads(final.content)["id"] == str(MAX_TODO_NUMBER)
    exhausted = terminal_provider.invoke("todo_create", {"content": "never"})
    assert not exhausted.ok and exhausted.error == "task id space exhausted"
    assert len(terminal_callbacks) == 1

    version_store = SessionTodoStore.from_snapshot(
        {
            "next_id": 2,
            "tasks": [
                {
                    "id": "1",
                    "version": MAX_TODO_NUMBER,
                    "content": "max version",
                    "status": "pending",
                }
            ],
        }
    )
    version_callbacks = []
    version_provider = make_provider(
        root=tmp_path,
        todo_store=version_store,
        on_todo_change=lambda tasks: version_callbacks.append(tasks),
    )
    exhausted_version = version_provider.invoke(
        "todo_update",
        {"id": "1", "expected_version": MAX_TODO_NUMBER, "content": "x"},
    )
    assert not exhausted_version.ok
    assert exhausted_version.error == "task version exhausted"
    assert version_callbacks == []


def test_todo_callback_failure_is_committed_success_with_fixed_private_log(
    tmp_path, caplog
):
    sentinel = "TOKEN=abc123 /private/credential/task-secret"

    def fail_callback(tasks):
        raise RuntimeError(sentinel)

    store = SessionTodoStore()
    provider = make_provider(
        root=tmp_path,
        todo_store=store,
        on_todo_change=fail_callback,
    )
    caplog.set_level("WARNING", logger="tldw_chatbook.Agents.session_todo_store")

    result = provider.invoke("todo_create", {"content": "committed"})

    expected = {
        "id": "1",
        "version": 1,
        "content": "committed",
        "status": "pending",
    }
    _assert_compact_json(result, expected)
    assert store.get("1") == expected
    messages = [
        record.getMessage()
        for record in caplog.records
        if record.name == "tldw_chatbook.Agents.session_todo_store"
    ]
    assert messages == ["Session todo change callback failed."]
    records = [
        record
        for record in caplog.records
        if record.name == "tldw_chatbook.Agents.session_todo_store"
    ]
    assert len(records) == 1
    record = records[0]
    assert record.exc_info is None
    assert record.exc_text is None
    assert record.stack_info is None
    assert record.args == ()
    standard_keys = set(logging.makeLogRecord({}).__dict__) | {"message", "asctime"}
    assert set(record.__dict__) <= standard_keys
    structured_values = " ".join(repr(value) for value in record.__dict__.values())
    observed_log = " ".join(
        (caplog.text, record.getMessage(), repr(record.args), structured_values)
    )
    assert all(fragment not in observed_log for fragment in sentinel.split())


@pytest.mark.parametrize("character", ["x", "é"], ids=["ascii", "multibyte"])
def test_todo_list_pages_are_complete_byte_bounded_and_cursor_stable(
    tmp_path, character
):
    store = SessionTodoStore()
    provider = make_provider(root=tmp_path, todo_store=store)
    text = character * MAX_TODO_CONTENT_CHARS
    for _ in range(MAX_TODO_ITEMS):
        result = provider.invoke("todo_create", {"content": text, "activeForm": text})
        assert result.ok

    first_result = provider.invoke("todo_list", {})
    first_page = json.loads(first_result.content)
    assert first_page["next_cursor"] is not None
    assert len(first_result.content.encode("utf-8")) <= _TASK_RESULT_LIMIT
    assert "\\u00e9" not in first_result.content
    seen_ids = [task["id"] for task in first_page["tasks"]]

    page_end = first_page["tasks"][-1]
    deleted = provider.invoke(
        "todo_update",
        {
            "id": page_end["id"],
            "expected_version": page_end["version"],
            "status": "deleted",
        },
    )
    assert deleted.ok
    added = provider.invoke("todo_create", {"content": text, "activeForm": text})
    assert added.ok and json.loads(added.content)["id"] == "51"

    cursor = first_page["next_cursor"]
    while cursor is not None:
        result = provider.invoke("todo_list", {"cursor": cursor})
        assert result.ok
        assert len(result.content.encode("utf-8")) <= _TASK_RESULT_LIMIT
        assert "… [truncated]" not in result.content
        page = json.loads(result.content)
        if page["next_cursor"] is not None:
            assert page["tasks"]
            assert page["next_cursor"] == page["tasks"][-1]["id"]
        seen_ids.extend(task["id"] for task in page["tasks"])
        cursor = page["next_cursor"]

    assert seen_ids == [str(number) for number in range(1, 52)]
    assert len(seen_ids) == len(set(seen_ids))
    _assert_compact_json(
        provider.invoke("todo_list", {"cursor": str(MAX_TODO_NUMBER)}),
        {"tasks": [], "next_cursor": None},
    )


def test_oversized_todo_result_fails_before_generic_result_fitting(
    tmp_path, monkeypatch
):
    import tldw_chatbook.Agents.local_tool_provider as provider_module

    store = SessionTodoStore()
    store.create(content="small")
    provider = make_provider(root=tmp_path, todo_store=store)
    monkeypatch.setattr(
        store,
        "get",
        lambda task_id: {
            "id": "1",
            "version": 1,
            "content": "x" * (_TASK_RESULT_LIMIT + 1),
            "status": "pending",
        },
    )
    fit_calls = []
    original_fit = provider_module._fit_result

    def spy_fit(text):
        fit_calls.append(text)
        return original_fit(text)

    monkeypatch.setattr(provider_module, "_fit_result", spy_fit)

    result = provider.invoke("todo_get", {"id": "1"})

    assert not result.ok
    assert result.error == "task result exceeds the result limit"
    assert fit_calls == []


def test_todo_boundary_record_tombstone_and_list_are_complete_portable_json(tmp_path):
    max_id = str(MAX_TODO_NUMBER)
    record_store = SessionTodoStore.from_snapshot(
        {
            "next_id": MAX_TODO_NUMBER + 1,
            "tasks": [
                {
                    "id": max_id,
                    "version": MAX_TODO_NUMBER,
                    "content": "boundary",
                    "status": "completed",
                }
            ],
        }
    )
    record_provider = make_provider(root=tmp_path, todo_store=record_store)
    record = record_provider.invoke("todo_get", {"id": max_id})
    listed = record_provider.invoke("todo_list", {})

    tombstone_store = SessionTodoStore.from_snapshot(
        {
            "next_id": MAX_TODO_NUMBER,
            "tasks": [
                {
                    "id": str(MAX_TODO_NUMBER - 1),
                    "version": MAX_TODO_NUMBER - 1,
                    "content": "delete boundary",
                    "status": "pending",
                }
            ],
        }
    )
    tombstone_provider = make_provider(root=tmp_path, todo_store=tombstone_store)
    tombstone = tombstone_provider.invoke(
        "todo_update",
        {
            "id": str(MAX_TODO_NUMBER - 1),
            "expected_version": MAX_TODO_NUMBER - 1,
            "status": "deleted",
        },
    )

    for result in (record, listed, tombstone):
        assert result.ok
        payload = json.loads(result.content)
        assert len(result.content.encode("utf-8")) <= _TASK_RESULT_LIMIT
        records = payload.get("tasks", [payload]) if isinstance(payload, dict) else []
        for item in records:
            if "id" in item:
                assert 1 <= int(item["id"]) <= MAX_TODO_NUMBER
            if "version" in item:
                assert 1 <= item["version"] <= MAX_TODO_NUMBER
    assert json.loads(tombstone.content) == {
        "id": str(MAX_TODO_NUMBER - 1),
        "deleted": True,
        "version": MAX_TODO_NUMBER,
    }


# -- web_deep_search: gated registration (task-1356 Task 6) -----------------
#
# Double opt-in: absent from the catalog (and therefore from MCP exposure,
# which reuses this same provider) unless [tools] web_deep_search_enabled is
# explicitly true. `_default_specs` reads the gate via a MODULE-LEVEL
# `get_cli_setting` import (not the function-local imports the other web_*
# tools use) specifically so it is patchable here without touching real
# config -- see local_tool_provider.py's own import block.


def _enable_deep_search(monkeypatch):
    monkeypatch.setattr(
        "tldw_chatbook.Agents.local_tool_provider.get_cli_setting",
        lambda section, key, default=None: (
            True if (section, key) == ("tools", "web_deep_search_enabled") else default
        ),
    )


def test_web_deep_search_absent_by_default(tmp_path):
    p = make_provider(root=tmp_path)
    assert "local:web_deep_search" not in [e.id for e in p.list_catalog()]


def test_web_deep_search_present_when_enabled(tmp_path, monkeypatch):
    _enable_deep_search(monkeypatch)
    p = make_provider(root=tmp_path)
    ids = [e.id for e in p.list_catalog()]
    assert "local:web_deep_search" in ids
    schema = p.load_schema("local:web_deep_search")
    assert schema.parameters["required"] == ["question"]
    assert p.hub_tool_for("web_deep_search").tags == ()
    desc = p.hub_tool_for("web_deep_search").description
    assert "LLM calls" in desc  # cost shape is model-facing


def test_web_deep_search_spec_schema(tmp_path, monkeypatch):
    _enable_deep_search(monkeypatch)
    p = make_provider(root=tmp_path)
    schema = p.load_schema("local:web_deep_search")
    props = schema.parameters["properties"]
    assert props["question"]["type"] == "string"
    assert props["engine"]["type"] == "string"
    assert "duckduckgo" in props["engine"]["enum"]
    for engine in ("exa", "serper", "yandex"):
        assert engine in props["engine"]["enum"]
    assert props["max_results"]["type"] == "integer"
    for optional in ("engine", "max_results"):
        assert optional not in schema.parameters["required"]


def _set_deep_search_gate_raw(monkeypatch, raw_value):
    """Patch the gate to return an arbitrary RAW TOML value (no coercion)."""
    monkeypatch.setattr(
        "tldw_chatbook.Agents.local_tool_provider.get_cli_setting",
        lambda section, key, default=None: (
            raw_value
            if (section, key) == ("tools", "web_deep_search_enabled")
            else default
        ),
    )


def test_web_deep_search_gate_string_false_stays_disabled(tmp_path, monkeypatch):
    # Regression (Qodo, PR #1422): get_cli_setting returns raw TOML values,
    # and the string "false" is truthy -- raw truthiness on the gate would
    # ENABLE the tool from a config that plainly says false.
    _set_deep_search_gate_raw(monkeypatch, "false")
    p = make_provider(root=tmp_path)
    assert "local:web_deep_search" not in [e.id for e in p.list_catalog()]


def test_web_deep_search_gate_unrecognized_string_fails_closed(tmp_path, monkeypatch):
    _set_deep_search_gate_raw(monkeypatch, "enabled-ish")
    p = make_provider(root=tmp_path)
    assert "local:web_deep_search" not in [e.id for e in p.list_catalog()]


def test_web_deep_search_gate_string_true_enables(tmp_path, monkeypatch):
    # Same coercion contract as load_settings: a string "true" is an
    # unambiguous operator intent to enable.
    _set_deep_search_gate_raw(monkeypatch, "true")
    p = make_provider(root=tmp_path)
    assert "local:web_deep_search" in [e.id for e in p.list_catalog()]


def test_web_deep_search_description_states_restart_requirement(tmp_path, monkeypatch):
    _enable_deep_search(monkeypatch)
    p = make_provider(root=tmp_path)
    desc = p.hub_tool_for("web_deep_search").description
    assert "restart" in desc
    assert "web_deep_search_enabled" in desc


def test_web_deep_search_handler_threads_three_params(tmp_path, monkeypatch):
    _enable_deep_search(monkeypatch)
    seen = {}

    def fake_web_deep_search(question, engine=None, max_results=None):
        seen.update(question=question, engine=engine, max_results=max_results)
        return "the answer"

    monkeypatch.setattr(
        "tldw_chatbook.Tools.web_tool_impls.web_deep_search", fake_web_deep_search
    )
    p = make_provider(root=tmp_path)
    r = p.invoke(
        "local:web_deep_search",
        {"question": "why is the sky blue", "engine": "bing", "max_results": 3},
    )
    assert r.ok
    assert r.content == "the answer"
    assert seen == {
        "question": "why is the sky blue",
        "engine": "bing",
        "max_results": 3,
    }


def test_web_deep_search_handler_omits_optional_params_as_none(tmp_path, monkeypatch):
    _enable_deep_search(monkeypatch)
    seen = {}

    def fake_web_deep_search(question, engine=None, max_results=None):
        seen.update(question=question, engine=engine, max_results=max_results)
        return "the answer"

    monkeypatch.setattr(
        "tldw_chatbook.Tools.web_tool_impls.web_deep_search", fake_web_deep_search
    )
    p = make_provider(root=tmp_path)
    r = p.invoke("local:web_deep_search", {"question": "why is the sky blue"})
    assert r.ok
    assert seen == {
        "question": "why is the sky blue",
        "engine": None,
        "max_results": None,
    }


def test_web_deep_search_pinned_catalog_list_unchanged_by_default(tmp_path):
    # Absence-by-default means the pinned default catalog (asserted verbatim
    # in test_catalog_lists_default_specs_with_local_ids) does not grow when
    # the gate is off -- this is a second witness at the boundary, not a
    # replacement for that test.
    p = make_provider(root=tmp_path)
    assert [e.name for e in p.list_catalog()] == [
        "fs_list",
        "fs_read",
        "fs_write",
        "fs_mkdir",
        "fs_edit",
        "fs_patch",
        "fs_glob",
        "fs_grep",
        "git_status",
        "git_diff",
        "git_log",
        "git_blame",
        "git_branches",
        "web_fetch",
        "web_search",
        "web_crawl",
        "watchlists_list_sources",
        "watchlists_list_collections",
        "watchlists_search_items",
        "watchlists_get_item",
        "watchlists_list_briefings",
        "watchlists_get_briefing",
        "watchlists_get_operations_status",
        "watchlists_get_operation_status",
        "watchlists_create_sources",
        "watchlists_create_collection",
        "watchlists_update_collection_sources",
        "watchlists_check_sources",
        "watchlists_set_briefing_schedule",
        "watchlists_generate_briefing",
    ]


def test_timeout_for_overrides_only_web_deep_search(tmp_path, monkeypatch):
    # Fix round 1: at the shipped 240 default this still yields 290.0 --
    # exactly the constant this derived override replaced -- so default
    # behavior for every OTHER tool (and the "only web_deep_search gets an
    # override" shape) is unchanged.
    _enable_deep_search(monkeypatch)
    p = make_provider(root=tmp_path)
    assert p.timeout_for("local:web_deep_search") == 290.0
    assert p.timeout_for("web_deep_search") == 290.0
    assert p.timeout_for("local:web_search") is None
    assert p.timeout_for("local:fs_list") is None
    # A tool that doesn't even exist must not raise -- same "no override"
    # answer as any other unrecognized name.
    assert p.timeout_for("local:nonexistent") is None


def test_timeout_for_tracks_configured_deep_search_timeout_s(tmp_path, monkeypatch):
    # The override used to be a hardcoded 290.0 regardless of
    # [SearchSettings] deep_search_timeout_s -- for any configured value in
    # 256-299 (a range the shipped config template explicitly invited) that
    # fired the outer override BEFORE the tool's own graceful
    # deadline/grace/join sequence finished. It must now DERIVE from the
    # same settings seam the tool itself reads (_deep_search_settings), not
    # config internals.
    _enable_deep_search(monkeypatch)
    p = make_provider(root=tmp_path)
    monkeypatch.setattr(
        web_tool_impls, "_deep_search_settings", lambda: {"deep_search_timeout_s": 270}
    )
    # 270 + 30 (wait_for grace) + 5 (thread-join slack) + 15 (jitter) = 320,
    # which exceeds the tool's own 305s internal worst case (270 + 35).
    assert p.timeout_for("local:web_deep_search") == 320.0


def test_timeout_for_falls_back_on_malformed_deep_search_timeout_s(
    tmp_path, monkeypatch
):
    # A malformed raw TOML value must not reach the derived override
    # unfiltered -- it goes through _deep_search_settings' own coercion
    # (falls back to the 240 default, per config._get_int_timeout_value)
    # exactly like the tool's own read of the same key, so the outer
    # ceiling and the tool's internal deadline never disagree about a bad
    # config value. Deliberately exercises the REAL _deep_search_settings
    # (unlike the wholesale fake above) to prove that end-to-end coercion
    # chain still holds through the new derivation.
    _enable_deep_search(monkeypatch)
    p = make_provider(root=tmp_path)
    import tldw_chatbook.config as config_module

    def fake_get_cli_setting(section, key=None, default=None):
        if key == "deep_search_timeout_s":
            return "abc"  # not float()-able
        return default

    monkeypatch.setattr(config_module, "get_cli_setting", fake_get_cli_setting)
    assert p.timeout_for("local:web_deep_search") == 290.0


# --- TASK-28238 phase 1: stale-write guard -- record-on-read ---


def _guard_provider(tmp_path):
    """Real-executor provider rooted at tmp_path for guard tests."""
    return make_provider(root=tmp_path, use_default_executor=True, allow_write=True)


def test_fs_read_records_whole_file_hash(tmp_path):
    import hashlib
    from tldw_chatbook.Agents.fs_read_ledger import canonical_ledger_key

    target = tmp_path / "a.txt"
    target.write_text("line1\nline2\nline3\n")
    provider = _guard_provider(tmp_path)
    with use_run_id("run-a"):
        result = provider.invoke("local:fs_read", {"path": "a.txt", "limit": 1})
    assert result.ok
    key = canonical_ledger_key(target.resolve())
    stamp = provider._read_ledger.stamp_for("run-a", key)
    assert stamp is not None
    # whole-file hash, not the windowed first line
    assert stamp.sha256 == hashlib.sha256(target.read_bytes()).hexdigest()


def test_fs_read_of_missing_path_records_absent(tmp_path):
    from tldw_chatbook.Agents.fs_read_ledger import canonical_ledger_key

    provider = _guard_provider(tmp_path)
    with use_run_id("run-a"):
        result = provider.invoke("local:fs_read", {"path": "nope.txt"})
    assert not result.ok  # fs_read itself still errors as today
    key = canonical_ledger_key((tmp_path / "nope.txt").resolve())
    stamp = provider._read_ledger.stamp_for("run-a", key)
    assert stamp is not None and stamp.is_absent


def test_fs_read_of_refused_path_records_nothing(tmp_path):
    provider = _guard_provider(tmp_path)
    with use_run_id("run-a"):
        result = provider.invoke("local:fs_read", {"path": "../outside.txt"})
    assert not result.ok
    # nothing recorded under this run at all
    assert provider._read_ledger._by_run.get("run-a") in (None, {})


# --- TASK-28238 phase 1: fs_write staleness (CAS injection) ---


def test_two_writer_race_refuses_second_writer(tmp_path):
    """AC#4: A reads, B writes, A's write refuses naming the conflict."""
    target = tmp_path / "shared.txt"
    target.write_text("original\n")
    provider = _guard_provider(tmp_path)
    with use_run_id("run-a"):
        assert provider.invoke("local:fs_read", {"path": "shared.txt"}).ok
    with use_run_id("run-b"):
        assert provider.invoke(
            "local:fs_write", {"path": "shared.txt", "content": "B's version\n"}
        ).ok
    with use_run_id("run-a"):
        result = provider.invoke(
            "local:fs_write", {"path": "shared.txt", "content": "A's version\n"}
        )
    assert not result.ok
    # NOTE (ruling 2): ToolResult.blocked(...) stores the refusal on
    # .error, not .content -- adapted from the brief's literal text.
    text = str(result.error)
    assert "Stale write refused" in text and "shared.txt" in text
    # B's content survived; A did not clobber
    assert target.read_text() == "B's version\n"


def test_own_read_write_write_chain_never_false_positives(tmp_path):
    target = tmp_path / "mine.txt"
    target.write_text("v1\n")
    provider = _guard_provider(tmp_path)
    with use_run_id("run-a"):
        assert provider.invoke("local:fs_read", {"path": "mine.txt"}).ok
        assert provider.invoke(
            "local:fs_write", {"path": "mine.txt", "content": "v2\n"}
        ).ok
        assert provider.invoke(
            "local:fs_write", {"path": "mine.txt", "content": "v3\n"}
        ).ok
    assert target.read_text() == "v3\n"


def test_blind_write_proceeds_unchanged(tmp_path):
    provider = _guard_provider(tmp_path)
    with use_run_id("run-a"):
        result = provider.invoke(
            "local:fs_write", {"path": "new.txt", "content": "hello\n"}
        )
    assert result.ok
    assert (tmp_path / "new.txt").read_text() == "hello\n"


def test_absent_then_created_by_peer_refuses(tmp_path):
    provider = _guard_provider(tmp_path)
    with use_run_id("run-a"):
        provider.invoke("local:fs_read", {"path": "soon.txt"})  # records ABSENT
    with use_run_id("run-b"):
        assert provider.invoke(
            "local:fs_write", {"path": "soon.txt", "content": "B first\n"}
        ).ok
    with use_run_id("run-a"):
        result = provider.invoke(
            "local:fs_write", {"path": "soon.txt", "content": "A's create\n"}
        )
    assert not result.ok
    assert "Stale write refused" in str(result.error)
    assert (tmp_path / "soon.txt").read_text() == "B first\n"


def test_model_supplied_precondition_wins_over_ledger(tmp_path):
    import hashlib

    target = tmp_path / "explicit.txt"
    target.write_text("old\n")
    provider = _guard_provider(tmp_path)
    with use_run_id("run-a"):
        provider.invoke("local:fs_read", {"path": "explicit.txt"})
    # peer changes the file
    target.write_text("peer\n")
    current = hashlib.sha256(target.read_bytes()).hexdigest()
    with use_run_id("run-a"):
        result = provider.invoke(
            "local:fs_write",
            {"path": "explicit.txt", "content": "mine\n", "expected_sha256": current},
        )
    # model's explicit (correct, current) precondition wins -> write proceeds
    assert result.ok
    assert target.read_text() == "mine\n"


# --- TASK-28238 phase 1: fs_edit / fs_patch staleness (pre-hash) ---


def test_edit_race_refuses_second_writer(tmp_path):
    target = tmp_path / "shared.py"
    target.write_text("x = 1\n")
    provider = _guard_provider(tmp_path)
    with use_run_id("run-a"):
        assert provider.invoke("local:fs_read", {"path": "shared.py"}).ok
    with use_run_id("run-b"):
        assert provider.invoke(
            "local:fs_write", {"path": "shared.py", "content": "x = 2\n"}
        ).ok
    with use_run_id("run-a"):
        result = provider.invoke(
            "local:fs_edit",
            {"path": "shared.py", "old_string": "x = 1", "new_string": "x = 99"},
        )
    assert not result.ok
    # NOTE (ruling 2, same as Task 3): ToolResult.blocked(...) stores the
    # refusal on .error, not .content -- adapted from the brief's literal
    # text.
    assert "Stale write refused" in str(result.error)
    assert target.read_text() == "x = 2\n"


def test_edit_without_prior_read_proceeds(tmp_path):
    target = tmp_path / "blind.py"
    target.write_text("y = 1\n")
    provider = _guard_provider(tmp_path)
    with use_run_id("run-a"):
        result = provider.invoke(
            "local:fs_edit",
            {"path": "blind.py", "old_string": "y = 1", "new_string": "y = 2"},
        )
    assert result.ok
    assert target.read_text() == "y = 2\n"


def test_patch_with_one_stale_target_refuses_whole_patch(tmp_path):
    a = tmp_path / "a.txt"
    b = tmp_path / "b.txt"
    a.write_text("alpha\n")
    b.write_text("beta\n")
    provider = _guard_provider(tmp_path)
    with use_run_id("run-a"):
        assert provider.invoke("local:fs_read", {"path": "a.txt"}).ok
        assert provider.invoke("local:fs_read", {"path": "b.txt"}).ok
    with use_run_id("run-b"):
        assert provider.invoke(
            "local:fs_write", {"path": "b.txt", "content": "beta CHANGED\n"}
        ).ok
    diff = (
        "--- a/a.txt\n+++ b/a.txt\n@@ -1 +1 @@\n-alpha\n+alpha2\n"
        "--- a/b.txt\n+++ b/b.txt\n@@ -1 +1 @@\n-beta\n+beta2\n"
    )
    with use_run_id("run-a"):
        result = provider.invoke("local:fs_patch", {"diff": diff})
    assert not result.ok
    assert "Stale write refused" in str(result.error)
    # NEITHER file was touched -- whole patch refused
    assert a.read_text() == "alpha\n"
    assert b.read_text() == "beta CHANGED\n"


# --- TASK-28238 phase 1: update-after-write ---


def test_read_edit_edit_chain_never_false_positives(tmp_path):
    target = tmp_path / "chain.py"
    target.write_text("n = 1\n")
    provider = _guard_provider(tmp_path)
    with use_run_id("run-a"):
        assert provider.invoke("local:fs_read", {"path": "chain.py"}).ok
        assert provider.invoke(
            "local:fs_edit",
            {"path": "chain.py", "old_string": "n = 1", "new_string": "n = 2"},
        ).ok
        second = provider.invoke(
            "local:fs_edit",
            {"path": "chain.py", "old_string": "n = 2", "new_string": "n = 3"},
        )
    assert second.ok, str(second.error)
    assert target.read_text() == "n = 3\n"


def test_write_updates_ledger_so_peer_race_still_detected_after(tmp_path):
    """After my own write, a PEER's change is still caught on my next write."""
    target = tmp_path / "then.txt"
    target.write_text("v1\n")
    provider = _guard_provider(tmp_path)
    with use_run_id("run-a"):
        provider.invoke("local:fs_read", {"path": "then.txt"})
        assert provider.invoke(
            "local:fs_write", {"path": "then.txt", "content": "v2\n"}
        ).ok
    with use_run_id("run-b"):
        assert provider.invoke(
            "local:fs_write", {"path": "then.txt", "content": "peer\n"}
        ).ok
    with use_run_id("run-a"):
        result = provider.invoke(
            "local:fs_write", {"path": "then.txt", "content": "v3\n"}
        )
    assert not result.ok
    assert "Stale write refused" in str(result.error)


def test_fs_write_stamps_ledger_from_content_argument(tmp_path):
    """M2: the post-write stamp is the CONTENT ARG hash, not a disk re-read.

    Closes the microsecond window between our atomic replace and a re-read
    where a peer's write in between would get misrecorded as ours.
    """
    import hashlib

    from tldw_chatbook.Agents.fs_read_ledger import canonical_ledger_key

    target = tmp_path / "stamped.txt"
    provider = _guard_provider(tmp_path)
    with use_run_id("run-a"):
        assert provider.invoke(
            "local:fs_write", {"path": "stamped.txt", "content": "hello\n"}
        ).ok
    key = canonical_ledger_key(target.resolve())
    stamp = provider._read_ledger.stamp_for("run-a", key)
    assert stamp is not None
    encoded = "hello\n".encode("utf-8")
    assert stamp.sha256 == hashlib.sha256(encoded).hexdigest()
    assert stamp.size == len(encoded)


# --- TASK-28238 final-review fix wave (I1/M1/M4) ---


def test_fs_read_of_file_in_unreadable_dir_returns_error_not_raise(tmp_path):
    """I1: ``Path.is_file()`` re-raises OSError (e.g. EACCES) instead of
    swallowing it -- confirmed empirically: a chmod-0 parent dir makes
    ``resolve()`` succeed (no stat needed) but ``is_file()`` raise
    PermissionError. That must surface as a normal ToolResult error, not
    escape ``invoke()`` with an unredacted absolute path, and must record
    nothing in the ledger.
    """
    if os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0):
        pytest.skip("chmod 0o000 does not block root or apply on Windows")
    blocked_dir = tmp_path / "locked"
    blocked_dir.mkdir()
    target = blocked_dir / "secret.txt"
    target.write_text("hidden\n")
    blocked_dir.chmod(0o000)
    provider = _guard_provider(tmp_path)
    try:
        with use_run_id("run-a"):
            result = provider.invoke("local:fs_read", {"path": "locked/secret.txt"})
    finally:
        blocked_dir.chmod(0o755)
    assert not result.ok
    assert provider._read_ledger._by_run.get("run-a") in (None, {})


def test_cas_precondition_predicate_excludes_lock_contention():
    """M1: the two genuine CAS refusals match; portalocker contention does
    not, even though all three share the "write precondition failed: "
    prefix.
    """
    is_cas = local_tool_provider._is_cas_precondition_failure
    assert is_cas("write precondition failed: target digest changed")
    assert is_cas("write precondition failed: target is present")
    assert not is_cas("write precondition failed: target is being modified")


def test_lock_contention_is_not_relabeled_stale_write(tmp_path):
    """M1: a WorkspaceToolExecutionError for lock contention must surface
    as the generic worker error, not get relabeled "Stale write refused"
    just because a stale_guard happened to be armed.
    """
    import dataclasses

    from tldw_chatbook.Tools.workspace_tool_executor import (
        WorkspaceToolExecutionError,
    )

    target = tmp_path / "contended.txt"
    target.write_text("v1\n")
    provider = _guard_provider(tmp_path)

    def _raise_contention(*_args, **_kwargs):
        # "tool_failure" is the real code the worker maps a LocalToolError
        # to (Tools/workspace_tool_worker.py) -- the code under which
        # _workspace_execution_error_result passes the message through
        # unchanged rather than substituting a fixed refusal string.
        raise WorkspaceToolExecutionError(
            "tool_failure", "write precondition failed: target is being modified"
        )

    with use_run_id("run-a"):
        assert provider.invoke("local:fs_read", {"path": "contended.txt"}).ok
        # LocalToolSpec is frozen -- swap the whole spec, not the attr.
        original_spec = provider._specs["fs_write"]
        provider._specs["fs_write"] = dataclasses.replace(
            original_spec, handler=_raise_contention
        )
        try:
            result = provider.invoke(
                "local:fs_write", {"path": "contended.txt", "content": "v2\n"}
            )
        finally:
            provider._specs["fs_write"] = original_spec
    assert not result.ok
    assert "Stale write refused" not in str(result.error)
    assert "target is being modified" in str(result.error)


def test_cleanup_unproven_notifies_exact_admitted_root_before_refusal(tmp_path):
    """A cleanup failure poisons ownership before its refusal is returned."""
    observed = []
    authority = _agent_authority(tmp_path)
    object.__setattr__(
        authority, "on_cleanup_unproven", lambda: observed.append("seen")
    )
    provider = _guard_provider(tmp_path)
    provider.admit_run_workspace_root(RUN, authority)
    spec = provider._path_specs_by_alias[authority.alias]["fs_read"]

    def fail(_args):
        raise WorkspaceToolExecutionError("cleanup_unproven", "private/path leaked")

    provider._path_specs_by_alias[authority.alias]["fs_read"] = dataclasses.replace(
        spec, handler=fail
    )
    result = provider.invoke("local:fs_read", {"path": "note.txt"})

    assert observed == ["seen"]
    assert not result.ok
    assert "private/path leaked" not in str(result.error)


def test_cleanup_unproven_observer_failure_preserves_original_refusal(tmp_path, capsys):
    """Observer failure stays bounded and cannot replace the cleanup refusal."""
    authority = _agent_authority(tmp_path)

    def observer():
        raise RuntimeError("private/path leaked")

    object.__setattr__(authority, "on_cleanup_unproven", observer)
    provider = _guard_provider(tmp_path)
    provider.admit_run_workspace_root(RUN, authority)
    spec = provider._path_specs_by_alias[authority.alias]["fs_read"]

    def fail(_args):
        raise WorkspaceToolExecutionError("cleanup_unproven")

    provider._path_specs_by_alias[authority.alias]["fs_read"] = dataclasses.replace(
        spec, handler=fail
    )
    result = provider.invoke("local:fs_read", {"path": "note.txt"})
    captured = capsys.readouterr()

    assert not result.ok
    assert result.error == LOCAL_WORKER_FAILED_REFUSAL
    assert result.dispatch_state == "uncertain"
    assert "private/path leaked" not in captured.err


def test_fs_write_dry_run_previews_even_with_stale_stamp(tmp_path):
    """M4: dry_run must preview, not stale-refuse -- nothing is written so
    there is no clobber risk.
    """
    target = tmp_path / "preview.txt"
    target.write_text("original\n")
    provider = _guard_provider(tmp_path)
    with use_run_id("run-a"):
        assert provider.invoke("local:fs_read", {"path": "preview.txt"}).ok
    with use_run_id("run-b"):
        assert provider.invoke(
            "local:fs_write", {"path": "preview.txt", "content": "B's version\n"}
        ).ok
    with use_run_id("run-a"):
        result = provider.invoke(
            "local:fs_write",
            {"path": "preview.txt", "content": "A's preview\n", "dry_run": True},
        )
    assert result.ok, str(result.error)
    assert "Stale write refused" not in str(result.content)
    # nothing written
    assert target.read_text() == "B's version\n"


# --- Qodo round (PR #2341): empty run_id disables the ledger ---


def test_fs_read_without_run_binding_records_nothing(tmp_path):
    """An empty run_id (current_run_id() == "") means no run identity --
    the process-lived MCP server provider serves MANY independent clients
    that would otherwise all share the SAME "" bucket, so one client's
    write would refresh the stamp another client read. No identity ->
    nothing recorded. ``use_run_id("")`` reproduces that condition (the
    module's autouse ``_dispatching_run`` fixture otherwise always binds a
    real run id, so an inner ``use_run_id("")`` is how this module gets to
    "no run identity" rather than by never binding at all).
    """
    target = tmp_path / "a.txt"
    target.write_text("line1\n")
    provider = _guard_provider(tmp_path)
    with use_run_id(""):
        result = provider.invoke("local:fs_read", {"path": "a.txt"})
    assert result.ok
    assert provider._read_ledger._by_run == {}


def test_write_without_run_binding_is_not_guarded(tmp_path):
    """With no run identity bound, a read-then-peer-write-then-write
    sequence is NOT guarded -- pre-feature behavior for callers with no
    run identity (e.g. the MCP server provider)."""
    target = tmp_path / "shared.txt"
    target.write_text("original\n")
    provider = _guard_provider(tmp_path)
    with use_run_id(""):
        assert provider.invoke("local:fs_read", {"path": "shared.txt"}).ok
    with use_run_id("run-b"):
        assert provider.invoke(
            "local:fs_write", {"path": "shared.txt", "content": "B's version\n"}
        ).ok
    with use_run_id(""):
        result = provider.invoke(
            "local:fs_write", {"path": "shared.txt", "content": "unguarded\n"}
        )
    assert result.ok, str(result.error)
    assert target.read_text() == "unguarded\n"


# --- Qodo round (PR #2341): dry-run previews bypass the pre-check ---


def test_fs_patch_dry_run_previews_even_with_stale_stamp(tmp_path):
    """fs_patch's dry_run must preview, not stale-refuse -- a preview never
    writes, so there is no clobber risk for the pre-check to guard against
    (fs_write's own injection already skips on dry_run; the fs_edit/fs_patch
    pre-check must skip the same way). The diff's own context matches the
    CURRENT disk content ("beta"), not the stale ledger stamp ("alpha"), so
    a failure here can only come from the pre-check, not a genuine
    diff/content mismatch.
    """
    target = tmp_path / "stale.txt"
    target.write_text("alpha\n")
    provider = _guard_provider(tmp_path)
    with use_run_id("run-a"):
        assert provider.invoke("local:fs_read", {"path": "stale.txt"}).ok
    with use_run_id("run-b"):
        assert provider.invoke(
            "local:fs_write", {"path": "stale.txt", "content": "beta\n"}
        ).ok
    diff = "--- a/stale.txt\n+++ b/stale.txt\n@@ -1 +1 @@\n-beta\n+beta2\n"
    with use_run_id("run-a"):
        result = provider.invoke("local:fs_patch", {"diff": diff, "dry_run": True})
    assert result.ok, str(result.error)
    assert "Stale write refused" not in str(result.content)
    # disk untouched by the preview
    assert target.read_text() == "beta\n"


# --- TASK-28238 phase 2: per-run agent worktree roots ---


def _agent_authority(root, alias="agent-x"):
    import os as _os

    root = Path(root).resolve()
    identities = []
    for component in (*reversed(root.parents), root):
        value = _os.lstat(component)
        identities.append((str(component), value.st_dev, value.st_ino, value.st_mode))
    return RunAdmittedWorkspaceRoot(
        workspace_id="agent-worktree",
        binding_id=alias,
        alias=alias,
        root=root,
        locator_fingerprint="f" * 64,
        root_identity=tuple(identities),
        allow_write=True,
        guard=lambda write: root.is_dir(),
        workspace_executor=InProcessWorkspaceExecutor(root),
    )


def test_admitted_run_routes_fs_tools_to_worktree(tmp_path):
    shared = tmp_path / "shared"
    worktree = tmp_path / "wt"
    shared.mkdir()
    worktree.mkdir()
    provider = _guard_provider(shared)
    provider.admit_run_workspace_root("run-iso", _agent_authority(worktree))
    with use_run_id("run-iso"):
        result = provider.invoke(
            "local:fs_write", {"path": "out.txt", "content": "isolated\n"}
        )
    assert result.ok, str(result.error)
    assert (worktree / "out.txt").read_text() == "isolated\n"
    assert not (shared / "out.txt").exists()


def test_unmapped_run_unchanged_and_retire_restores(tmp_path):
    shared = tmp_path / "shared"
    worktree = tmp_path / "wt"
    shared.mkdir()
    worktree.mkdir()
    provider = _guard_provider(shared)
    provider.admit_run_workspace_root("run-iso", _agent_authority(worktree))
    # a DIFFERENT run still writes to the shared root
    with use_run_id("run-other"):
        assert provider.invoke(
            "local:fs_write", {"path": "s.txt", "content": "shared\n"}
        ).ok
    assert (shared / "s.txt").read_text() == "shared\n"
    # retire: the isolated run falls back to the shared root
    provider.retire_run_workspace_root("run-iso")
    with use_run_id("run-iso"):
        assert provider.invoke(
            "local:fs_write", {"path": "back.txt", "content": "home\n"}
        ).ok
    assert (shared / "back.txt").read_text() == "home\n"
    assert not (worktree / "back.txt").exists()


def test_agent_root_write_permission_enforced(tmp_path):
    shared = tmp_path / "shared"
    worktree = tmp_path / "wt"
    shared.mkdir()
    worktree.mkdir()
    provider = _guard_provider(shared)
    authority = _agent_authority(worktree)
    object.__setattr__(authority, "allow_write", False)
    provider.admit_run_workspace_root("run-ro", authority)
    with use_run_id("run-ro"):
        result = provider.invoke("local:fs_write", {"path": "no.txt", "content": "x\n"})
    assert not result.ok  # write refused by authority machinery


# --- TASK-28238 phase 2 T3 review fixes: alias-collision guard + TOCTOU ---


def test_admit_rejects_alias_colliding_with_static_admitted_root(tmp_path):
    shared = tmp_path / "shared"
    worktree = tmp_path / "wt"
    shared.mkdir()
    worktree.mkdir()
    static_root = admitted_root(
        alias="folder-stable-a",
        root=shared,
        allow_write=True,
        executor=RecordingWorkspaceExecutor(),
    )
    provider = make_provider(root=shared, admitted_roots=(static_root,))
    with pytest.raises(ValueError, match="already in use"):
        provider.admit_run_workspace_root(
            "run-iso", _agent_authority(worktree, alias="folder-stable-a")
        )


def test_admit_rejects_alias_colliding_with_another_live_agent_run(tmp_path):
    shared = tmp_path / "shared"
    wt_a = tmp_path / "wt-a"
    wt_b = tmp_path / "wt-b"
    shared.mkdir()
    wt_a.mkdir()
    wt_b.mkdir()
    provider = _guard_provider(shared)
    provider.admit_run_workspace_root("run-a", _agent_authority(wt_a, alias="agent-x"))
    with pytest.raises(ValueError, match="already in use"):
        provider.admit_run_workspace_root(
            "run-b", _agent_authority(wt_b, alias="agent-x")
        )


def test_retire_never_drops_a_static_alias_spec_cache(tmp_path):
    shared = tmp_path / "shared"
    worktree = tmp_path / "wt"
    shared.mkdir()
    worktree.mkdir()
    static_root = admitted_root(
        alias="folder-stable-a",
        root=shared,
        allow_write=True,
        executor=RecordingWorkspaceExecutor(),
    )
    provider = make_provider(root=shared, admitted_roots=(static_root,))
    # Bypass admit's own collision guard to exercise retire's independent
    # belt-and-suspenders check -- admit should never let this state occur,
    # but retire must not rely on that alone.
    colliding = _agent_authority(worktree, alias="folder-stable-a")
    provider._agent_roots["run-iso"] = colliding
    assert "folder-stable-a" in provider._path_specs_by_alias
    provider.retire_run_workspace_root("run-iso")
    assert "folder-stable-a" in provider._path_specs_by_alias


def test_vanished_agent_alias_cache_returns_honest_refusal_not_crash(tmp_path):
    shared = tmp_path / "shared"
    worktree = tmp_path / "wt"
    shared.mkdir()
    worktree.mkdir()
    provider = _guard_provider(shared)
    authority = _agent_authority(worktree)
    provider.admit_run_workspace_root("run-iso", authority)
    # Simulate the narrow TOCTOU: the alias's dispatch-spec cache entry
    # vanishes (e.g. a concurrent retire elsewhere) between authority
    # selection and the dispatch site's raw index -- `_agent_roots` still
    # maps the run; only the spec cache is gone.
    provider._path_specs_by_alias.pop(authority.alias, None)
    with use_run_id("run-iso"):
        result = provider.invoke(
            "local:fs_write", {"path": "out.txt", "content": "x\n"}
        )
    assert not result.ok
    assert not (worktree / "out.txt").exists()


@pytest.mark.parametrize(
    "raw,unanswered,expected",
    [
        ("deny", False, "denied"),
        ("deny", True, None),
        ("approve_once", False, "approved"),
        ("timeout", False, None),
        (None, False, None),
        ({}, False, None),
    ],
)
def test_local_direct_callback_answer_authority(tmp_path, raw, unanswered, expected):
    from tldw_chatbook.Chat.console_chat_controller import ApprovalDecisions

    decisions = ApprovalDecisions({"fs_list": raw})
    if unanswered:
        decisions.unresolved_keys = frozenset({"fs_list"})
    provider = make_provider(
        state=ASK, root=tmp_path, approval_callback=lambda rows: decisions
    )
    result = provider.invoke("local:fs_list", {"path": "."})
    assert result.approval_decision == expected
    assert result.ok == (raw == "approve_once")


@pytest.mark.parametrize(
    "state,callback,expected", [(DENY, None, "denied"), (ASK, None, None)]
)
def test_local_actual_off_vs_missing_callback(tmp_path, state, callback, expected):
    provider = make_provider(state=state, root=tmp_path, approval_callback=callback)
    result = provider.invoke_detailed("local:fs_list", {"path": "."})
    assert not result.result.ok and result.result.outcome == "blocked"
    assert result.result.approval_decision == expected
    assert result.dispatch_started is False


@pytest.mark.parametrize("unanswered,expected", [(False, "denied"), (True, None)])
def test_local_stamped_answer_scope_and_clear(tmp_path, unanswered, expected):
    from tldw_chatbook.Chat.console_chat_controller import ApprovalDecisions

    provider = make_provider(state=ASK, root=tmp_path)
    decisions = ApprovalDecisions({"fs_list": "deny"})
    if unanswered:
        decisions.unresolved_keys = frozenset({"fs_list"})
    provider.apply_batch_decisions(RUN, decisions)
    with provider.stamp_scope(RUN):
        provider.apply_batch_decisions(RUN, {"fs_list": "approve_once"})
    assert provider.invoke("local:fs_list", {"path": "."}).approval_decision == expected
    with use_run_id("other"):
        assert provider.invoke("local:fs_list", {"path": "."}).approval_decision is None
    provider.apply_batch_decisions(RUN, {})
    assert provider.invoke("local:fs_list", {"path": "."}).approval_decision is None


@pytest.mark.bootstrap_profile
@pytest.mark.parametrize(
    "failure,expected",
    [
        ("tool_failure", "approved"),
        ("root_pin_failed", None),
        ("protocol_failure", "approved"),
    ],
)
def test_local_approved_execution_failure_preserves_only_valid_fact(
    tmp_path, failure, expected
):
    provider = make_provider(
        state=ASK,
        root=tmp_path,
        workspace_executor=RecordingWorkspaceExecutor(error=failure),
    )
    provider.apply_batch_decisions(RUN, {"fs_list": "approve_once"})
    result = provider.invoke_detailed("local:fs_list", {"path": "."})
    assert not result.result.ok
    assert result.result.approval_decision == expected
    assert result.dispatch_started is True


@pytest.mark.parametrize("unanswered,expected", [(False, "denied"), (True, None)])
def test_local_builder_preserves_selected_name_fallback_fact(
    tmp_path, unanswered, expected
):
    from tldw_chatbook.Agents.agent_models import ToolCall, normalize_tool_review
    from tldw_chatbook.Chat.console_chat_controller import (
        ApprovalDecisions,
        build_local_review_hook,
    )

    provider = make_provider(state=ASK, root=tmp_path)
    decisions = ApprovalDecisions({"fs_list": "deny"})
    if unanswered:
        decisions.unresolved_keys = frozenset({"fs_list"})
    review = build_local_review_hook(provider, lambda rows: decisions)
    value = normalize_tool_review(
        review([ToolCall("fs_list", {"path": "."}, "c1")], RUN)["c1"]
    )
    assert value.approval_decision == expected
    assert provider.invoke("local:fs_list", {"path": "."}).approval_decision == expected


# -- Phase 3a (task 15): LocalRoot | RemoteRoot type boundary ----------------
#
# Spec: "Remote roots never touch the laptop's disk." A RemoteRoot in the
# ``root`` slot of a run authority must fail LOUDLY at every consumer that
# still does laptop-disk work (Phase 3b/3c migrate those sites), never
# silently read the laptop's filesystem. The laptop-IO tripwires below
# monkeypatch the primitives those sites would have used.


def _remote_authority(
    *,
    executor: RecordingWorkspaceExecutor | None,
) -> RunAdmittedWorkspaceRoot:
    from tldw_chatbook.Tools.remote_root_types import RemoteRoot

    return RunAdmittedWorkspaceRoot(
        workspace_id="workspace-1",
        binding_id="binding-remote",
        alias="binding-remote",
        root=RemoteRoot(
            alias="binding-remote",
            canonical_locator="devbox:/srv/www",
            root="/srv/www",
            binding_id="binding-remote",
        ),
        locator_fingerprint="fingerprint-remote",
        root_identity=(("/srv/www", 99, 7, 0o40755),),
        allow_write=True,
        guard=lambda _write: True,
        workspace_executor=executor,
    )


@pytest.fixture
def _laptop_disk_tripwire(monkeypatch: pytest.MonkeyPatch):
    """Blow up on any laptop filesystem touch of the remote root's paths."""
    import builtins

    remote_paths = ("/srv/www", "/srv")
    real_open = builtins.open
    real_lstat = os.lstat

    def tripwire_open(file, *args, **kwargs):
        if isinstance(file, (str, Path)) and any(
            str(file).startswith(prefix) for prefix in remote_paths
        ):
            raise AssertionError(f"laptop open() on remote path: {file}")
        return real_open(file, *args, **kwargs)

    def tripwire_lstat(path, *args, **kwargs):
        if any(str(path).startswith(prefix) for prefix in remote_paths):
            raise AssertionError(f"laptop lstat() on remote path: {path}")
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", tripwire_open)
    monkeypatch.setattr(os, "lstat", tripwire_lstat)


@pytest.fixture
def _default_specs_without_config_reads(monkeypatch: pytest.MonkeyPatch):
    """Keep provider construction off the live config machinery.

    ``_default_specs`` reads the web-deep-search gate through
    ``get_cli_setting``; under this repo's sandboxed test-config redirect
    that read trips the KNOWN pre-existing Backup_Recovery environment
    failure (task-15 brief: compare against base). These tests exercise
    the Phase 3a root-type boundary, not the config bootstrap, so the
    gate is pinned to its disabled default instead.
    """
    monkeypatch.setattr(
        local_tool_provider, "get_cli_setting", lambda *args, **kwargs: False
    )


def test_remote_root_authority_without_executor_fails_loud_at_composition(
    tmp_path, monkeypatch, _default_specs_without_config_reads
):
    import tldw_chatbook.Tools.workspace_tool_executor as wte

    def blow_up(*_args, **_kwargs):
        raise AssertionError(
            "composition must not capture any root locally in this test"
        )

    monkeypatch.setattr(wte, "capture_directory_chain", blow_up)
    authority = _remote_authority(executor=None)

    # Direct construction: the test helper's make_provider eagerly builds
    # its default InProcessWorkspaceExecutor (setdefault evaluates the
    # default), which would trip the unconditional capture tripwire for
    # the provider's own LOCAL base root -- not what this test pins.
    with pytest.raises(TypeError, match="remote root reached laptop-disk path"):
        LocalToolProvider(
            workspace_root=tmp_path,
            resolve_state=lambda _hub: ALLOW,
            kill_switch=lambda: False,
            workspace_executor=RecordingWorkspaceExecutor(),
            admitted_roots=(authority,),
        )


def test_remote_agent_authority_admission_fails_loud_without_executor(
    tmp_path, _default_specs_without_config_reads
):
    provider = make_provider(root=tmp_path, use_default_executor=True)

    with pytest.raises(TypeError, match="remote root reached laptop-disk path"):
        provider.admit_run_workspace_root(
            "run-remote", _remote_authority(executor=None)
        )


def test_path_targets_maps_remote_targets_lexically_no_laptop_disk(
    tmp_path, _laptop_disk_tripwire, _default_specs_without_config_reads
):
    """Task 19 (review Important 1): the Phase 3a fail-loudly boundary is
    GONE — path_targets maps a RemoteRoot authority's targets LEXICALLY
    (the executor request builder's normalizer, zero laptop disk), so
    the instruction ledger receives real remote scopes and nested
    AGENTS.md files activate before remote ops run."""
    from pathlib import Path

    provider = make_provider(
        root=tmp_path,
        admitted_roots=(_remote_authority(executor=RecordingWorkspaceExecutor()),),
    )

    targets = provider.path_targets("local:fs_read", {"path": "notes.txt"})

    assert [target.kind for target in targets] == ["exact"]
    assert targets[0].path == Path("/srv/www/notes.txt")

    with pytest.raises(ValueError):
        provider.path_targets("local:fs_read", {"path": "../escape.txt"})
    with pytest.raises(ValueError):
        provider.path_targets("local:fs_write", {"path": ".git/config", "content": "x"})


@pytest.mark.parametrize(("rule_form", "path_form"), (("NFC", "NFD"), ("NFD", "NFC")))
def test_remote_path_targets_refuse_other_normalization_of_an_exclusion(
    tmp_path,
    rule_form,
    path_form,
    _laptop_disk_tripwire,
    _default_specs_without_config_reads,
):
    """TASK-37655: the preflight mirror folds like the worker, so an excluded
    name in either spelling is refused before any approval card renders."""
    from tldw_chatbook.Tools.local_tool_impls import LocalToolError
    from tldw_chatbook.Utils.sensitive_paths import SensitiveExclusion

    rule = SensitiveExclusion(
        "file", unicodedata.normalize(rule_form, "Données/naïve.txt")
    )
    authority = dataclasses.replace(
        _remote_authority(executor=RecordingWorkspaceExecutor()),
        exclusions_provider=lambda: (rule,),
    )
    provider = make_provider(root=tmp_path, admitted_roots=(authority,))

    with pytest.raises(LocalToolError, match="protected path"):
        provider.path_targets(
            "local:fs_read",
            {"path": unicodedata.normalize(path_form, "Données/naïve.txt")},
        )


def test_remote_root_dispatch_completes_with_lexical_redaction(
    tmp_path, _laptop_disk_tripwire, _default_specs_without_config_reads
):
    """Task 17 (Phase 3c): the CAS/redaction boundary wall is GONE.

    Pre-Task-17 this pinned the loud refusal at the redaction unwrap; the
    migrated contract dispatches through the authority's executor and
    redacts LEXICALLY against the RemoteRoot's locator spellings — with
    the laptop-disk tripwire still armed (zero laptop IO, ever).
    """
    executor = RecordingWorkspaceExecutor(result="1\tsee devbox:/srv/www/app.conf")
    provider = make_provider(
        root=tmp_path,
        admitted_roots=(_remote_authority(executor=executor),),
    )

    result = provider.invoke("local:fs_read", {"path": "notes.txt"})

    assert result.ok, result.error
    assert executor.calls == [("fs_read", {"path": "notes.txt"}, "read")]
    assert "/srv/www" not in result.content
    assert "devbox:/srv/www" not in result.content


def test_remote_root_write_dispatch_routes_through_the_executor(
    tmp_path, _laptop_disk_tripwire, _default_specs_without_config_reads
):
    """Task 17 (Phase 3c): the write CAS boundary wall is GONE too — a
    remote write dispatches through the authority's executor (the ledger
    re-stamp comes from the worker response / content argument, never a
    laptop hash), with the laptop-disk tripwire still armed."""
    executor = RecordingWorkspaceExecutor()
    provider = make_provider(
        root=tmp_path,
        admitted_roots=(_remote_authority(executor=executor),),
    )

    result = provider.invoke(
        "local:fs_write", {"path": "notes.txt", "content": "payload"}
    )

    assert result.ok, result.error
    assert executor.calls[0][0] == "fs_write"
    assert executor.calls[0][1]["path"] == "notes.txt"


def test_localroot_wrapped_authority_behaves_exactly_like_plain_path(
    tmp_path, _default_specs_without_config_reads
):
    from tldw_chatbook.Tools.remote_root_types import LocalRoot

    executor = RecordingWorkspaceExecutor()
    plain = admitted_root(
        alias="folder-plain", root=tmp_path, allow_write=True, executor=executor
    )
    wrapped_executor = RecordingWorkspaceExecutor()
    wrapped = dataclasses.replace(
        admitted_root(
            alias="folder-wrapped",
            root=tmp_path,
            allow_write=True,
            executor=wrapped_executor,
        ),
        root=LocalRoot(tmp_path),
    )

    plain_provider = make_provider(root=tmp_path, admitted_roots=(plain,))
    wrapped_provider = make_provider(root=tmp_path, admitted_roots=(wrapped,))

    plain_result = plain_provider.invoke("local:fs_read", {"path": "a.txt"})
    wrapped_result = wrapped_provider.invoke("local:fs_read", {"path": "a.txt"})

    assert plain_result.ok and wrapped_result.ok
    assert executor.calls == wrapped_executor.calls
    assert plain_result.content == wrapped_result.content
    assert plain_provider.path_targets("local:fs_read", {"path": "a.txt"}) == (
        wrapped_provider.path_targets("local:fs_read", {"path": "a.txt"})
    )


def test_display_authority_cannot_change_local_gate_or_schema(tmp_path):
    from tldw_chatbook.Chat.approval_presentation import profile_authority

    owner = profile_authority("local", "captured-profile", str(tmp_path), "call")
    specs = [
        LocalToolSpec(
            "fs_read",
            "Read",
            {"type": "object"},
            lambda args: "read",
            LocalToolExposure.CONSOLE_ONLY,
            (LocalApprovalEffect.PRIVATE_READ,),
        )
    ]
    legacy = LocalToolProvider(
        workspace_root=tmp_path, specs=specs, resolve_state=lambda _hub: ASK
    )
    provider = LocalToolProvider(
        workspace_root=tmp_path,
        specs=specs,
        resolve_state=lambda _hub: ASK,
        presentation_authority=owner,
    )
    args = {"path": "a.txt"}
    before = legacy.pending_gate_for("fs_read", args, "call-a")
    row = provider.pending_gate_for("fs_read", args, "call-a")
    assert row.presentation_authority == owner
    assert (row.options, row.reason, row.arguments, row.call_id) == (
        before.options,
        before.reason,
        before.arguments,
        before.call_id,
    )
    assert provider.load_schema("local:fs_read") == legacy.load_schema("local:fs_read")
    assert not provider.invoke("local:fs_read", args).ok


def test_pending_summary_preserves_original_nested_inputs_outside_legacy_serialization(
    tmp_path,
):
    from tldw_chatbook.Chat.approval_presentation import (
        capture_approval_view,
        profile_authority,
    )
    from tldw_chatbook.Chat.console_chat_controller import _build_approval_payload
    from tldw_chatbook.Chat.permission_summary_service import (
        pending_calls_info_from_payload,
    )

    owner = profile_authority("local", "captured-profile", str(tmp_path), "call")
    spec = LocalToolSpec(
        "save_character",
        "Save",
        {"type": "object"},
        lambda args: "saved",
        LocalToolExposure.CONSOLE_ONLY,
        (LocalApprovalEffect.MUTATES_LOCAL,),
        approval_arguments=lambda args: {"summary": args["character"]["name"].upper()},
    )
    provider = LocalToolProvider(
        workspace_root=tmp_path,
        specs=[spec],
        resolve_state=lambda hub: ASK,
        presentation_authority=owner,
    )
    original = {
        "character": {"name": "Ada", "private_note": "private-original-body"},
        "tags": ["one", "two"],
    }
    row = provider.pending_gate_for("save_character", original, "call-a")
    assert row.arguments == {"summary": "ADA"}
    assert row.captured_arguments == original
    assert row.captured_arguments is not original
    view = capture_approval_view(
        [row], round_id="r", session_id="s", run_id="run", revision=1
    )
    assert view.rows[0].argument_sets == (original,)
    assert "private-original-body" not in " ".join(view.rows[0].targets)
    payload = _build_approval_payload("r", "s", "run", [row], 0, None)
    assert payload["calls"][0]["arguments"] == {"summary": "ADA"}
    assert "captured_arguments" not in payload["calls"][0]
    assert "private-original-body" not in json.dumps(
        pending_calls_info_from_payload(payload["calls"])
    )
    assert "allow_matching" not in row.options
    original["character"]["private_note"] = "modified"
    assert (
        row.captured_arguments["character"]["private_note"] == "private-original-body"
    )


@pytest.fixture
def workflow_file_authorization(tmp_path, monkeypatch):
    """Issue the real private accepted phase custody for provider boundary tests."""
    from contextlib import closing
    from threading import Event
    from types import SimpleNamespace

    from Tests.DB.test_workflow_runs import planned
    from tldw_chatbook.Agents import automatic_work_runtime, run_log
    from tldw_chatbook.Chat.console_workflow_runs import (
        _accept_workflow_phase,
        native_workflow_qualified,
    )
    from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB

    if not native_workflow_qualified():
        pytest.skip("native workflow platform qualification required")
    setting = lambda key, default: True if key == "workflow_runs_enabled" else default
    monkeypatch.setattr(run_log, "_setting", setting)
    monkeypatch.setattr(automatic_work_runtime, "_setting", setting)
    with closing(AgentRunsDB(tmp_path / "workflow.db")) as db:
        db.automatic_work.recover(current_owner_id="owner")
        snap = planned(db, tmp_path)
        attempt = db.automatic_work.prepare_workflow_phase(
            snap.id,
            revision_id=1,
            phase_id="phase-1",
            owner_id="owner",
            session_id="session",
            command_id="approve",
        )
        session = SimpleNamespace(
            id="session", persisted_conversation_id=snap.request.conversation_id
        )
        controller = SimpleNamespace(
            _disposed=False,
            _shutdown_requested=Event(),
            _agent_bridge=SimpleNamespace(runs_db=db),
            _fleet_wake=SimpleNamespace(runtime_owner_id="owner"),
            store=SimpleNamespace(sessions=lambda: [session]),
        )
        yield _accept_workflow_phase(controller, attempt.id, session_id="session")


@pytest.mark.bootstrap_profile
@pytest.mark.parametrize("evicted", [False, True])
@pytest.mark.parametrize("supplied_digest", [False, True])
def test_workflow_write_requires_observed_content(
    tmp_path, workflow_file_authorization, evicted, supplied_digest
):
    import hashlib

    from tldw_chatbook.Agents.fs_read_ledger import ReadLedger

    target = tmp_path / "a.txt"
    target.write_text("old\n")
    provider = make_provider(root=tmp_path, allow_write=True)
    provider._read_ledger = ReadLedger(max_paths_per_run=1)
    if evicted:
        assert provider.invoke("fs_read", {"path": "a.txt"}).ok
        (tmp_path / "b.txt").write_text("other\n")
        assert provider.invoke("fs_read", {"path": "b.txt"}).ok
    args = {"path": "a.txt", "content": "mine\n"}
    if supplied_digest:
        args["expected_sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
    with workflow_file_authorization.context.scope():
        receipt = provider.invoke_detailed("fs_write", args)
    assert not receipt.result.ok
    assert "workflow fs_write requires" in receipt.result.error
    assert receipt.result.dispatch_state == "not_started"
    assert not receipt.dispatch_started
    assert target.read_text() == "old\n"


@pytest.mark.bootstrap_profile
def test_workflow_write_absence_then_repeated_content(
    tmp_path, workflow_file_authorization
):
    provider = make_provider(root=tmp_path, allow_write=True)
    with workflow_file_authorization.context.scope():
        assert provider.invoke(
            "fs_write", {"path": "new.txt", "content": "one\n", "expected_absent": True}
        ).ok
        assert provider.invoke("fs_write", {"path": "new.txt", "content": "two\n"}).ok
        assert provider.invoke("fs_write", {"path": "new.txt", "content": "three\n"}).ok
    assert (tmp_path / "new.txt").read_text() == "three\n"


@pytest.mark.bootstrap_profile
def test_workflow_write_cannot_override_observation(
    tmp_path, workflow_file_authorization
):
    import hashlib

    target = tmp_path / "a.txt"
    target.write_text("old\n")
    provider = make_provider(root=tmp_path, allow_write=True)
    assert provider.invoke("fs_read", {"path": "a.txt"}).ok
    target.write_text("peer\n")
    with workflow_file_authorization.context.scope():
        result = provider.invoke(
            "fs_write",
            {
                "path": "a.txt",
                "content": "mine\n",
                "expected_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            },
        )
    assert not result.ok
    assert target.read_text() == "peer\n"


@pytest.mark.bootstrap_profile
def test_workflow_remote_write_uses_worker_observation(
    tmp_path, workflow_file_authorization, _laptop_disk_tripwire
):
    from tldw_chatbook.Agents.fs_read_ledger import ReadLedger
    from tldw_chatbook.Tools.remote_workspace_executor import (
        RemoteWorkspaceExecutionError,
        run_bundle_loopback_frames,
    )

    class LoopbackExecutor:
        def __init__(self):
            self.calls = []
            self.builder = WorkspaceToolExecutor(tmp_path)

        def execute(self, operation, arguments, *, intent):
            self.calls.append((operation, dict(arguments)))
            request = self.builder._build_request(operation, arguments, intent=intent)
            frames = run_bundle_loopback_frames(
                tmp_path, json.loads(request.to_bytes())
            )
            response = frames[-1]
            if response["outcome"] != "success":
                raise RemoteWorkspaceExecutionError(
                    response["code"], response["error"], admitted=len(frames) == 2
                )
            return response["result"]

    executor = LoopbackExecutor()
    provider = make_provider(
        root=tmp_path, admitted_roots=(_remote_authority(executor=executor),)
    )
    provider._read_ledger = ReadLedger(max_paths_per_run=1)
    (tmp_path / "a.txt").write_bytes(b"old\r\n")
    (tmp_path / "b.txt").write_bytes(b"other\n")
    with workflow_file_authorization.context.scope():
        assert not provider.invoke("fs_write", {"path": "a.txt", "content": "blind"}).ok
        assert executor.calls == []
        assert provider.invoke("fs_read", {"path": "a.txt"}).ok
        assert provider.invoke("fs_write", {"path": "a.txt", "content": "one\r\n"}).ok
        assert provider.invoke("fs_write", {"path": "a.txt", "content": "two\r\n"}).ok
        writes = [args for op, args in executor.calls if op == "fs_write"]
        assert all("expected_sha256" in args for args in writes)
        assert writes[0]["expected_sha256"] != writes[1]["expected_sha256"]
        assert provider.invoke("fs_read", {"path": "b.txt"}).ok
        dispatched = len(executor.calls)
        assert not provider.invoke(
            "fs_write", {"path": "a.txt", "content": "evicted"}
        ).ok
        assert len(executor.calls) == dispatched
        assert provider.invoke(
            "fs_write",
            {"path": "new.txt", "content": "created", "expected_absent": True},
        ).ok
    assert (tmp_path / "a.txt").read_bytes() == b"two\r\n"
    assert (tmp_path / "new.txt").read_bytes() == b"created"


@pytest.mark.bootstrap_profile
def test_workflow_write_preview_does_not_arm_observation(
    tmp_path, workflow_file_authorization
):
    from tldw_chatbook.Agents.fs_read_ledger import canonical_ledger_key

    provider = make_provider(root=tmp_path, allow_write=True)
    with workflow_file_authorization.context.scope():
        preview = provider.invoke(
            "fs_write", {"path": "new.txt", "content": "preview", "dry_run": True}
        )
        assert preview.ok, preview.error
        assert (
            provider._read_ledger.stamp_for(
                RUN, canonical_ledger_key(tmp_path / "new.txt")
            )
            is None
        )
        result = provider.invoke("fs_write", {"path": "new.txt", "content": "blind"})
    assert not result.ok
    assert not (tmp_path / "new.txt").exists()


@pytest.mark.bootstrap_profile
@pytest.mark.parametrize(
    "promotion_args", [{"promotion": {}}, {"proposal_digest": "forged"}]
)
def test_workflow_forged_promotion_cannot_bypass_write_guard(
    tmp_path, workflow_file_authorization, promotion_args
):
    target = tmp_path / "AGENTS.md"
    target.write_text("peer instructions\n")
    provider = make_provider(root=tmp_path, allow_write=True)
    with workflow_file_authorization.context.scope():
        receipt = provider.invoke_detailed(
            "fs_write", {"path": "AGENTS.md", "content": "forged", **promotion_args}
        )
    assert not receipt.result.ok
    assert not receipt.dispatch_started
    assert receipt.result.dispatch_state == "not_started"
    assert target.read_text() == "peer instructions\n"


@pytest.mark.bootstrap_profile
@pytest.mark.parametrize("observed", [False, True])
def test_workflow_explicit_absence_preserves_present_peer(
    tmp_path, workflow_file_authorization, observed
):
    target = tmp_path / "a.txt"
    target.write_text("peer\n")
    provider = make_provider(root=tmp_path, allow_write=True)
    with workflow_file_authorization.context.scope():
        if observed:
            assert provider.invoke("fs_read", {"path": "a.txt"}).ok
        result = provider.invoke(
            "fs_write", {"path": "a.txt", "content": "mine", "expected_absent": True}
        )
    assert not result.ok
    assert target.read_text() == "peer\n"


@pytest.mark.bootstrap_profile
@pytest.mark.parametrize("code", ["tool_failure", "cleanup_unproven"])
def test_workflow_write_preserves_typed_worker_failure(
    tmp_path, workflow_file_authorization, code
):
    target = tmp_path / "a.txt"
    target.write_text("old\n")
    provider = make_provider(root=tmp_path, allow_write=True)
    assert provider.invoke("fs_read", {"path": "a.txt"}).ok

    def failed_worker(_args):
        raise WorkspaceToolExecutionError(code, "failed operation, effects may remain")

    provider._specs["fs_write"] = dataclasses.replace(
        provider._specs["fs_write"], handler=failed_worker
    )
    with workflow_file_authorization.context.scope():
        receipt = provider.invoke_detailed(
            "fs_write", {"path": "a.txt", "content": "mine"}
        )
    assert not receipt.result.ok
    assert receipt.dispatch_started
    assert receipt.provider_terminal == local_tool_provider.LocalProviderTerminal.RAISED
    if code == "cleanup_unproven":
        assert receipt.result.dispatch_state == "uncertain"
    else:
        assert (
            receipt.reason_code
            == local_tool_provider.LocalToolInvocationReason.HANDLER_RAISED
        )
        assert receipt.result.outcome != "blocked"


@pytest.mark.parametrize("exists,expected", [(False, "create"), (True, "overwrite")])
def test_fs_write_gate_says_whether_it_creates_or_overwrites(tmp_path, exists, expected):
    """TASK-47887: the write card names create or overwrite, read on the gate's
    worker so the card itself never touches the disk."""
    if exists:
        (tmp_path / "game.js").write_text("old", encoding="utf-8")
    provider = make_provider(state=ASK, root=tmp_path)
    gate = provider.pending_gate_for(
        "fs_write", {"path": "game.js", "content": "new"}, "call-a"
    )
    assert gate is not None
    assert gate.write_disposition == expected
    assert (tmp_path / "game.js").exists() is exists
    read = provider.pending_gate_for("fs_read", {"path": "game.js"}, "call-b")
    assert read is None or read.write_disposition == ""


@pytest.mark.parametrize(
    "exists,extra,expected",
    [
        (False, {"dry_run": True}, "dry_run"),
        (True, {"dry_run": True}, "dry_run"),
        (True, {"expected_absent": True}, "refused"),
        (False, {"expected_absent": True}, "create"),
    ],
)
def test_fs_write_disposition_reads_dry_run_and_expected_absent(
    tmp_path, exists, extra, expected
):
    """TASK-47887 review: a dry run said it creates or overwrites, and an
    expected_absent write to an existing file said it overwrites."""
    if exists:
        (tmp_path / "game.js").write_text("old", encoding="utf-8")
    provider = make_provider(state=ASK, root=tmp_path)
    gate = provider.pending_gate_for(
        "fs_write", {"path": "game.js", "content": "new", **extra}, "call-a"
    )
    assert gate is not None and gate.write_disposition == expected


def test_invoke_time_write_gate_carries_its_disposition(tmp_path):
    """TASK-47887 review: the gate built when a call is invoked (not batch
    reviewed) always read "Writes the file"."""
    provider = make_provider(state=ASK, root=tmp_path)
    gate, failed = provider._resolve_pending_gate(
        "fs_write",
        {"path": "new.js", "content": "x"},
        provider.hub_tool_for("fs_write"),
    )
    assert not failed and gate is not None
    assert gate.write_disposition == "create"
