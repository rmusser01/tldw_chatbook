"""The original model operation covers real local-peer SSH request retirement."""

import asyncio
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest
import toml

from Tests.agent_runs_owner import owned_agent_runs_db
from Tests.Backup_Recovery.restart_observation import _kill_tree, _wait_while_busy
from Tests.Chat.test_native_v2_command_events import until
from Tests.Chat.test_native_v2_mcp_events import (
    event_case as _event_case,
)
from Tests.Chat.test_native_v2_mcp_events import (
    hook_file as _hook_file,
)
from Tests.Chat.test_native_v2_mcp_events import (
    mcp_case as _mcp_case,
)
from Tests.Chat.test_native_v2_mcp_events import (
    native_console as _native_console,
)
from Tests.Chat.test_native_v2_mcp_events import (
    native_package as _native_package,
)
from Tests.Tools.test_remote_executor_ssh import FakeSsh
from tldw_chatbook.Chat.console_workflow_runs import native_workflow_qualified

event_case, hook_file, mcp_case = _event_case, _hook_file, _mcp_case
native_console, native_package = _native_console, _native_package

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.bootstrap_profile,
    pytest.mark.requires_cleanup,
    pytest.mark.skipif(
        not native_workflow_qualified(), reason="native POSIX platform required"
    ),
]


_SSH_STOP = (
    "Agent stopped: the cleanup of a remote SSH read could not be proven, so "
    "its workspace and storage stay held until you restart the app."
)

@pytest.fixture
async def ssh_console(mcp_case, hook_file, monkeypatch, tmp_path, request):
    from Tests.Agents.test_agent_service import fence
    from Tests.Chat.test_console_skill_substitution import _RecordingGateway
    from tldw_chatbook import config
    from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
    from tldw_chatbook.Chat.console_agent_bridge import ConsoleAgentBridge
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
    from tldw_chatbook.Tools import remote_workspace_transport as transport

    case, rig = mcp_case, mcp_case.rig
    from tldw_chatbook.Chat.console_project_instructions import (
        ProjectInstructionControlState,
    )
    from tldw_chatbook.Tools import workspace_file_roots

    monkeypatch.setattr(
        workspace_file_roots, "_default_registry_instance", rig.registry
    )
    rig.store.set_session_project_instruction_state(
        rig.session.id, ProjectInstructionControlState.legacy_disabled()
    )
    raw = toml.loads(hook_file.read_text())
    raw["console_ssh"] = {"session_worker": False, "bundle_cache": False}
    raw.setdefault("console", {})["local_tools_enabled"] = True
    hook_file.write_text(toml.dumps(raw))
    config.refresh_runtime_config_from_cli_config()
    fake = FakeSsh(tmp_path, monkeypatch)
    # TASK-41030: every helper process here ends once this process is gone. A
    # child test ends with its parent test's process, and uses its state
    # directory, which a killed child leaves.
    if "SSH_TEST_STATE" in os.environ:
        fake.state_dir = Path(os.environ["SSH_TEST_STATE"])
        parent = int(os.environ["SSH_TEST_PID"])

        def end_with_parent():
            while os.getppid() == parent:
                time.sleep(0.2)
            os._exit(1)

        threading.Thread(target=end_with_parent, daemon=True).start()
    monkeypatch.setenv("SSH_TEST_PID", str(os.getpid()))
    manager = transport.SshMasterManager(ssh_bin=str(fake.bin), enabled=False)
    monkeypatch.setattr(transport, "_MASTER_MANAGER", manager)
    workspace = tmp_path / "remote-workspace"
    workspace.mkdir()
    (workspace / "alpha.txt").write_text("original remote body\n")
    host = getattr(request, "param", {}).get("host", "fake-host")
    monkeypatch.setenv("FAKE_SSH_G_HOST", host)
    if getattr(request, "param", {}).get("local", False):
        binding = rig.registry.add_folder_binding(rig.session.workspace_id, workspace)
    else:
        binding = rig.registry.add_ssh_binding(
            rig.session.workspace_id,
            f"ssh://{host}{workspace}",
            python_interpreter=sys.executable,
            ssh_bin=str(fake.bin),
            allow_write=getattr(request, "param", {}).get("write", False),
        )
    case.service.approve_for_session("local:__local__", "fs_read")
    case.service.approve_for_session("local:__local__", "fs_edit")
    rig.store.persistence.db.close()
    rig.store.persistence = ChatPersistenceService(
        CharactersRAGDB(tmp_path / "console-chat.sqlite", "ssh-custody"),
        workspace_registry=rig.registry,
    )

    state = SimpleNamespace(
        before_model=None,
        reads=1,
        operations=[],
        finishes=[],
        native_returns=[],
        edit=False,
        virtual=getattr(request, "param", {}).get("virtual", False),
    )

    case.service.approve_for_session("local:__virtual_cli__", "cat")

    from tldw_chatbook.Agents.activation import _guard
    from tldw_chatbook.Agents.execution_capacity import ExecutionOwner

    reserve_tool = ExecutionOwner.reserve_tool

    def observe_operation(owner):
        operation = reserve_tool(owner)
        state.operations.append(operation)
        finish = operation.finish

        def observe_return():
            finish()
            from tldw_chatbook.Chat.console_ssh_custody import current_ssh_call

            state.native_returns.append(current_ssh_call())
            admission = _guard.context.get()
            state.finishes.append(
                (operation, admission, admission.live if admission else False)
            )

        operation.finish = observe_return
        return operation

    monkeypatch.setattr(ExecutionOwner, "reserve_tool", observe_operation)

    class Gateway(_RecordingGateway):
        async def stream_chat(self, resolution, messages, **kwargs):
            self.payloads.append(messages)
            if state.before_model is not None:
                await state.before_model(len(self.payloads))
            if len(self.payloads) == 1:
                yield fence(
                    "load_tools",
                    {
                        "ids": ["local:fs_read", "local:fs_edit"]
                        if state.edit
                        else ["virtual_cli:virtual_cli"]
                        if state.virtual
                        else ["local:fs_read"]
                    },
                )
            elif len(self.payloads) <= state.reads + 1:
                yield fence(
                    "virtual_cli" if state.virtual else "fs_read",
                    {
                        "command": "cat",
                        "argv": ["alpha.txt"],
                        "root_alias": getattr(
                            state, "virtual_alias", binding.binding_id
                        ),
                    }
                    if state.virtual
                    else {"path": "alpha.txt", "root_alias": binding.binding_id},
                )
            elif state.edit and len(self.payloads) == state.reads + 2:
                yield fence(
                    "fs_edit",
                    {
                        "path": "alpha.txt",
                        "root_alias": binding.binding_id,
                        "old_string": "original remote body",
                        "new_string": "edited remote body",
                    },
                )
            else:
                yield "read complete"

    gateway = Gateway()
    database = owned_agent_runs_db(tmp_path / "console-runs.sqlite", client_id="ssh-custody")
    bridge = ConsoleAgentBridge(
        agent_runs_db=database,
        store=rig.store,
        provider_gateway=gateway,
        skills_service=(
            rig.skills if getattr(request, "param", {}).get("skills", True) else None
        ),
        runtime_capacity=case.runtime.execution_capacity,
        get_hooks_v2=case.runtime.get_hooks_v2,
    )
    case.runtime.set_agent_bridge(bridge)
    rig.controller._agent_bridge = bridge
    rig.controller._agent_runtime_enabled = True
    rig.controller.provider_gateway = gateway
    state.case, state.rig, state.gateway = case, rig, gateway
    state.fake, state.manager, state.database = fake, manager, database
    state.config_file = hook_file
    state.root = tmp_path

    def submit(**kwargs):
        task = asyncio.create_task(
            rig.controller.submit_draft(
                "read the remote file", session_id=rig.session.id, **kwargs
            )
        )
        case.tasks.append(task)
        return task

    state.submit = submit
    try:
        yield state
    finally:
        database.close()
        shutil.rmtree(fake.state_dir, ignore_errors=True)
        assert_control_peers_ended(tmp_path)


def use_bound_stock_mcp(h, request):
    """Serve the app's own MCP sources, with every built-in MCP tool denied.

    `mcp_case` serves a custom manifest (`manifest_provider=dict`) from an
    unbound store. ADR-285 keeps such a source OPAQUE: its capture stays
    pending, or a caller snapshot of it is never witnessed. So no turn in that
    rig can admit a bounded footprint (TASK-41060). These stores sit in the
    selected profile's data folder, so they bind to backup custody, and the
    manifest is the real one. Denying its built-in tools empties the turn's
    MCP maximum without patching either check.

    The folder is the bootstrap profile every test in this process shares, and
    conftest restores only its `config.toml`. Both stores are put back as they
    were, absent included, or their denies fail later MCP tests (fu-BL2 I2).
    """
    from tldw_chatbook import config
    from tldw_chatbook.MCP import console_snapshot
    from tldw_chatbook.MCP.builtin_tool_policy import BUILTIN_MCP_SERVER_KEY
    from tldw_chatbook.MCP.local_control_service import (
        LocalMCPControlService,
        _default_manifest_provider,
    )
    from tldw_chatbook.MCP.local_store import LocalMCPStore
    from tldw_chatbook.MCP.permission_store import MCPPermissionStore

    data = config.get_user_data_dir()
    saved = {
        path: path.read_bytes() if path.exists() else None
        for path in (data / "local_mcp_store.json", data / "mcp_permissions.json")
    }

    def restore():
        for path, body in saved.items():
            if body is None:
                path.unlink(missing_ok=True)
            else:
                path.write_bytes(body)

    request.addfinalizer(restore)
    service = h.case.service
    service.local_service = LocalMCPControlService(
        store=LocalMCPStore(data / "local_mcp_store.json"),
        client=service.local_service.client,
    )
    service._permission_store = MCPPermissionStore(data / "mcp_permissions.json")
    for tool in _default_manifest_provider()["tools"]:
        service.set_tool_state(BUILTIN_MCP_SERVER_KEY, tool["name"], "deny")
    # The fixture's session grants went with the replaced permission store.
    for server, tool in (
        ("local:__local__", "fs_read"),
        ("local:__local__", "fs_edit"),
        ("local:__virtual_cli__", "cat"),
    ):
        service.approve_for_session(server, tool)
    # The real checks: the bound stock route, and the actual manifest's identity.
    assert console_snapshot.standard_console_sources(service)
    assert console_snapshot._mcp_metadata_is_closed(service)


@pytest.mark.parametrize(
    "ssh_console,opaque,custom_factory",
    [
        ({"skills": False}, False, False),
        # A skills service's install/script tools widen the claim when used;
        # their availability alone is bounded (TASK-40715, ADR-285 "Late
        # opaque widening").
        ({"skills": True}, False, False),
        # A replaced spec factory is an unknown identity: OPAQUE before it
        # runs (ADR-285 "Pure declaration correction", TASK-45831).
        ({"skills": False}, True, True),
    ],
    indirect=["ssh_console"],
    ids=["stock", "skills", "custom-factory"],
)
async def test_stock_local_declarations_keep_private_effects_bounded(
    ssh_console,
    opaque,
    custom_factory,
    monkeypatch,
    request,
):
    from dataclasses import replace

    from tldw_chatbook.Chat.console_ordinary_tree import current_ordinary_tree

    h = ssh_console
    # Every param runs on the closed stock-MCP setup, so only the local
    # source decides the footprint (TASK-45831).
    use_bound_stock_mcp(h, request)
    binding = h.rig.registry.list_runtime_bindings(h.rig.session.workspace_id)[0]
    h.rig.registry.remove_runtime_binding(binding.binding_id)
    h.case.service.set_tool_state("local:fixture", "fixture", "deny", tool=h.case.tool)
    h.reads = 0
    trees = []

    async def observe(_count):
        trees.append(current_ordinary_tree())

    h.before_model = observe
    from tldw_chatbook import config

    raw = toml.loads(h.config_file.read_text())
    raw.setdefault("tools", {})["read_file_enabled"] = True
    h.config_file.write_text(toml.dumps(raw))
    config.refresh_runtime_config_from_cli_config()
    constructions = []
    if custom_factory:
        from tldw_chatbook.Agents import local_tool_provider as local

        original = local._default_specs

        def custom(*args, **kwargs):
            tree = current_ordinary_tree()
            constructions.append(tree)
            return [
                replace(spec, worktree_effect="none")
                for spec in original(*args, **kwargs)
            ]

        monkeypatch.setattr(local, "_default_specs", custom)
    configuration = await h.rig.controller.capture_turn_configuration_snapshot(
        h.rig.session.id
    )
    tools = dict(configuration.tool_configuration)
    tools["agent_run_budget_maximum"] = replace(
        tools["agent_run_budget_maximum"], max_subagents=0
    )
    configuration = replace(configuration, tool_configuration=tools)
    assert not configuration.mcp_definition_maximum
    assert (await h.submit(configuration=configuration)).accepted
    assert trees and all(tree is trees[0] for tree in trees)
    assert trees[0].footprint.opaque is opaque, (
        "maximum missed the actual skills/runtime gate"
    )
    if not opaque:
        assert trees[0].builtin_maximum["read_file"] == "read"
        assert any(
            "read_file" in tools for tools in trees[0].builtin_providers.values()
        )
    if custom_factory:
        assert constructions and all(tree is trees[0] for tree in constructions)
        assert all(tree.footprint.opaque for tree in constructions), (
            "custom factory ran before opaque admission"
        )


@pytest.mark.parametrize(
    "ssh_console", [{"skills": False, "virtual": True}], indirect=True
)
@pytest.mark.parametrize("custom_factory", [False, True])
async def test_original_local_virtual_source_and_roots_are_in_initial_maximum(
    ssh_console, monkeypatch, custom_factory, request
):
    from dataclasses import replace

    from tldw_chatbook.Agents import virtual_cli_provider as virtual
    from tldw_chatbook.Chat.console_ordinary_tree import current_ordinary_tree

    h, seen, constructions = ssh_console, [], []
    # The closed stock-MCP setup for both params: a custom factory, not the
    # MCP source, must be what keeps its turn OPAQUE (TASK-45831).
    use_bound_stock_mcp(h, request)
    remote = h.rig.registry.list_runtime_bindings(h.rig.session.workspace_id)[0]
    h.rig.registry.remove_runtime_binding(remote.binding_id)
    local = h.root / "virtual-workspace"
    local.mkdir()
    (local / "alpha.txt").write_text("original local virtual body\n")
    binding = h.rig.registry.add_folder_binding(h.rig.session.workspace_id, local)
    h.virtual_alias = binding.binding_id
    h.case.service.set_tool_state("local:fixture", "fixture", "deny", tool=h.case.tool)
    original = virtual.VirtualCliProvider
    if custom_factory:

        def custom(**kwargs):
            tree = current_ordinary_tree()
            constructions.append((tree, tree.footprint.opaque))
            return original(**kwargs)

        monkeypatch.setattr(virtual, "VirtualCliProvider", custom)

    async def observe(_count):
        seen.append(current_ordinary_tree())

    h.before_model = observe
    configuration = await h.rig.controller.capture_turn_configuration_snapshot(
        h.rig.session.id
    )
    tools = dict(configuration.tool_configuration)
    tools["agent_run_budget_maximum"] = replace(
        tools["agent_run_budget_maximum"], max_subagents=0
    )
    assert (
        await h.submit(configuration=replace(configuration, tool_configuration=tools))
    ).accepted
    assert len(h.gateway.payloads) == 3 and "original local virtual body" in str(
        h.gateway.payloads[-1]
    )
    assert all(tree.footprint.opaque is custom_factory for tree in seen)
    assert seen[0].virtual_providers
    if custom_factory:
        assert constructions and all(
            tree is seen[0] and opaque for tree, opaque in constructions
        )


@pytest.mark.parametrize(
    "ssh_console", [{"skills": False, "virtual": True}], indirect=True
)
async def test_virtual_factory_replaced_after_capture_never_runs(
    ssh_console, monkeypatch, request
):
    """A bounded capture refuses a later factory swap before it runs (TASK-45831)."""
    from dataclasses import replace

    from tldw_chatbook.Agents import virtual_cli_provider as virtual
    from tldw_chatbook.Chat import console_ordinary_tree as ordinary

    h, constructions, footprints = ssh_console, [], []
    use_bound_stock_mcp(h, request)
    remote = h.rig.registry.list_runtime_bindings(h.rig.session.workspace_id)[0]
    h.rig.registry.remove_runtime_binding(remote.binding_id)
    local = h.root / "virtual-workspace"
    local.mkdir()
    (local / "alpha.txt").write_text("original local virtual body\n")
    binding = h.rig.registry.add_folder_binding(h.rig.session.workspace_id, local)
    h.virtual_alias = binding.binding_id
    h.case.service.set_tool_state("local:fixture", "fixture", "deny", tool=h.case.tool)
    original = virtual.VirtualCliProvider
    compose = h.rig.controller._compose_virtual_cli_provider

    def custom(**kwargs):
        constructions.append(ordinary.current_ordinary_tree())
        return original(**kwargs)

    def swap_then_compose(*args, **kwargs):
        # After admission, before the factory runs: the capture's own
        # re-check (admit_ordinary_turn) has already passed.
        footprints.append(ordinary.current_ordinary_tree().footprint)
        monkeypatch.setattr(virtual, "VirtualCliProvider", custom)
        return compose(*args, **kwargs)

    monkeypatch.setattr(
        h.rig.controller, "_compose_virtual_cli_provider", swap_then_compose
    )
    configuration = await h.rig.controller.capture_turn_configuration_snapshot(
        h.rig.session.id
    )
    tools = dict(configuration.tool_configuration)
    tools["agent_run_budget_maximum"] = replace(
        tools["agent_run_budget_maximum"], max_subagents=0
    )
    await asyncio.gather(
        h.submit(configuration=replace(configuration, tool_configuration=tools)),
        return_exceptions=True,
    )
    assert footprints and not footprints[0].opaque, "capture was not bounded"
    assert constructions == [], "replaced factory ran under the bounded claim"
    assert "original local virtual body" not in str(h.gateway.payloads)


@pytest.mark.parametrize("descriptor_replaced", [False, True])
async def test_original_startup_ssh_has_operation_before_reader_enqueue(
    ssh_console, monkeypatch, descriptor_replaced
):
    from tldw_chatbook.Chat.console_chat_controller import (
        list_project_instruction_bindings,
    )
    from tldw_chatbook.Chat.console_project_instructions import (
        ProjectInstructionControlState,
    )

    h = ssh_console
    selected = list_project_instruction_bindings(h.rig.session, h.rig.registry)[0]
    h.rig.store.set_session_project_instruction_state(
        h.rig.session.id,
        ProjectInstructionControlState(
            project_instructions_enabled=True,
            working_folder_binding_id=selected.binding.binding_id,
            working_folder_locator_fingerprint=selected.locator_fingerprint,
        ),
    )
    h.rig.controller._confirm_project_instruction_dispatch = lambda notice: "proceed"
    (h.root / "remote-workspace" / "AGENTS.md").write_text(
        "Original remote instructions.\n"
    )
    release, entered = h.root / "startup-release", h.root / "startup-io"
    h.fake.bin.write_text(
        h.fake.bin.read_text().replace(
            'exec sh -c "$remote_cmd"',
            'sh -c "$remote_cmd"\nrc=$?\n'
            '(touch "$SSH_IO_ENTERED"; while [ ! -f "$SSH_IO_RELEASE" ] && kill -0 "$SSH_TEST_PID" 2>/dev/null; do sleep .05; done) >&2 &\n'
            'exit "$rc"',
        )
    )
    monkeypatch.setenv("SSH_IO_ENTERED", str(entered))
    monkeypatch.setenv("SSH_IO_RELEASE", str(release))
    descriptor_reads = []
    if descriptor_replaced:
        from tldw_chatbook.Agents.project_instruction_resolver import (
            RemoteInstructionIO,
        )
        from tldw_chatbook.Chat import console_chat_controller as host

        original_reader = host._remote_instruction_io_for_selection

        def replacement(*args, **kwargs):
            io = original_reader(*args, **kwargs)

            def forbidden_descriptor(value):
                descriptor_reads.append(value)
                return value._executor

            monkeypatch.setattr(
                RemoteInstructionIO, "executor", property(forbidden_descriptor)
            )
            return io

        monkeypatch.setattr(host, "_remote_instruction_io_for_selection", replacement)
        h.reads = 0
    task = h.submit()
    try:
        await until(lambda: entered.exists() or task.done())
        if descriptor_replaced:
            assert (await task).accepted
            assert not descriptor_reads, (
                "source check invoked a replacement IO descriptor"
            )
            assert not entered.exists(), "changed IO source reached SSH"
            return
        assert entered.exists(), (
            task.result() if task.done() else "original startup did not run"
        )
        assert not h.gateway.payloads, "probe was reached only by a model call"
        assert h.case.runtime.execution_capacity.snapshot().tool_workers == 1, (
            "original remote startup reader ran without its physical operation"
        )
    finally:
        release.touch()
        await task


@pytest.mark.parametrize(
    "ssh_console,dispose",
    [
        ({"host": "ordinary-probe-live"}, False),
        ({"host": "ordinary-probe-dispose"}, True),
    ],
    indirect=["ssh_console"],
)
async def test_original_recovery_probe_retains_tree_after_turn_return(
    ssh_console, monkeypatch, dispose
):
    from tldw_chatbook.Chat.console_chat_controller import (
        _app_remote_binding_status_cache,
    )
    from tldw_chatbook.Tools.remote_workspace_transport import TransportFailureKind
    from tldw_chatbook.Workspaces.worktree_activity import WorktreeFootprint

    h = ssh_console
    binding = h.rig.registry.list_runtime_bindings(h.rig.session.workspace_id)[0]
    cache = _app_remote_binding_status_cache()
    cache.record_transport_failure(
        binding.binding_id, TransportFailureKind.UNREACHABLE, "controlled probe"
    )
    release, entered = h.root / "probe-release", h.root / "probe-io"
    h.fake.bin.write_text(
        h.fake.bin.read_text().replace(
            'exec sh -c "$remote_cmd"',
            'sh -c "$remote_cmd"\nrc=$?\n'
            '(touch "$SSH_IO_ENTERED"; while [ ! -f "$SSH_IO_RELEASE" ] && kill -0 "$SSH_TEST_PID" 2>/dev/null; do sleep .05; done) >&2 &\n'
            'exit "$rc"',
        )
    )
    monkeypatch.setenv("SSH_IO_ENTERED", str(entered))
    monkeypatch.setenv("SSH_IO_RELEASE", str(release))
    h.reads = 0
    task = h.submit()
    disposal = None
    try:
        await until(lambda: entered.exists() or task.done())
        assert entered.exists(), "original degraded-binding probe did not dispatch"
        result = await task
        assert result.accepted
        snapshot = h.case.runtime.execution_capacity.snapshot()
        assert snapshot.tool_workers == 1
        assert len(snapshot.executions) == 1 and snapshot.executions[0].root_finished
        with h.case.runtime.worktree_activity.prelaunch(
            footprint=WorktreeFootprint(opaque=True)
        ) as claim:
            assert claim is None, "probe return obligation lost original activity claim"
        if dispose:
            disposal = asyncio.create_task(h.case.runtime.dispose())
            await until(lambda: h.case.runtime._disposed)
            assert not disposal.done(), "disposal passed the original live probe"
    finally:
        release.touch()
        await task
        # The claim outlives the execution: the probe's thread first finishes its
        # operation, then closes the turn's storage, and only then retires the turn.
        await until(lambda: not h.case.runtime._ordinary_turns)
        if disposal is not None:
            await disposal
    direct = [
        call
        for call in h.native_returns
        if call is not None and call.source.authority is None
    ]
    assert len(direct) == 1
    assert (
        direct[0].finished
        and direct[0].requests
        and all(r.proven for r in direct[0].requests)
    )
    assert all(
        live
        for operation, admission, live in h.finishes
        if operation is direct[0].operation
    )
    with h.case.runtime.worktree_activity.prelaunch(
        footprint=WorktreeFootprint(opaque=True)
    ) as claim:
        assert claim is not None, "proven probe return did not retire original claim"


async def test_original_model_operation_waits_for_real_ssh_stderr_return(
    ssh_console, monkeypatch
):
    h = ssh_console
    release, entered = h.root / "release-io", h.root / "io-live"
    # The actual remote bundle exits; a real OS child retains its stderr pipe.
    h.fake.bin.write_text(
        h.fake.bin.read_text().replace(
            'exec sh -c "$remote_cmd"',
            'sh -c "$remote_cmd"\nrc=$?\n'
            '(touch "$SSH_IO_ENTERED"; while [ ! -f "$SSH_IO_RELEASE" ] && kill -0 "$SSH_TEST_PID" 2>/dev/null; do sleep .05; done) >&2 &\n'
            'exit "$rc"',
        )
    )
    monkeypatch.setenv("SSH_IO_ENTERED", str(entered))
    monkeypatch.setenv("SSH_IO_RELEASE", str(release))
    task = h.submit()
    try:
        await until(lambda: entered.exists() or task.done())
        assert entered.exists(), [p[-2:] for p in h.gateway.payloads]
        assert h.case.runtime.execution_capacity.snapshot().tool_workers == 1
        await asyncio.sleep(5)
        assert any(
            t.name.startswith("ssh-call-stderr-") and t.is_alive()
            for t in threading.enumerate()
        )
        assert h.case.runtime.execution_capacity.snapshot().tool_workers == 1, (
            "original fs_read operation retired while actual SSH stderr IO was live"
        )
    finally:
        release.touch()
        await task
        await until(
            lambda: (
                not any(
                    t.name.startswith("ssh-call-stderr-") and t.is_alive()
                    for t in threading.enumerate()
                )
            )
        )
    assert len(h.gateway.payloads) == 3
    assert "original remote body" in str(h.gateway.payloads[2])
    assert h.case.runtime.execution_capacity.snapshot().tool_workers == 0
    assert h.finishes and all(live for _, _, live in h.finishes)


@pytest.mark.parametrize("ssh_console", [{"virtual": True}], indirect=True)
async def test_original_virtual_model_operation_waits_for_real_ssh_stderr_return(
    ssh_console, monkeypatch
):
    await test_original_model_operation_waits_for_real_ssh_stderr_return(
        ssh_console, monkeypatch
    )
    calls = [call for call in ssh_console.native_returns if call is not None]
    assert calls and all(call.name == "virtual_cli" for call in calls)
    assert all(request.proven for call in calls for request in call.requests)


@pytest.mark.parametrize("ssh_console", [{"virtual": True}], indirect=True)
@pytest.mark.parametrize(
    "replacement", ["registry", "parser", "provider_descriptor", "callback"]
)
async def test_changed_original_virtual_source_refuses_after_enqueue(
    ssh_console, monkeypatch, replacement
):
    from tldw_chatbook.Agents.virtual_cli_provider import VirtualCliProvider
    from tldw_chatbook.Tools import virtual_cli_impls

    h, invoked = ssh_console, []
    start = threading.Thread.start

    def altered(*args, **kwargs):
        import traceback

        invoked.append(
            [(frame.name, frame.lineno) for frame in traceback.extract_stack(limit=12)]
        )
        raise AssertionError("replacement virtual source ran")

    def replace_before_start(thread):
        if thread.name == "tool-virtual_cli":
            (service,) = h.rig.controller._agent_bridge._fleet_services.values()
            provider = service.registry.resolve_owner_for_name("virtual_cli")[1]
            if replacement == "provider_descriptor":
                monkeypatch.setattr(VirtualCliProvider, "invoke", property(altered))
            elif replacement == "parser":
                monkeypatch.setattr(virtual_cli_impls, "parse_request", altered)
            elif replacement == "callback":
                monkeypatch.setattr(provider, "_resolve_state", altered)
            else:
                registry = next(
                    value
                    for alias, value in provider._registries_by_alias.items()
                    if alias.startswith("ssh-")
                )
                monkeypatch.setattr(registry, "execute", altered)
        return start(thread)

    monkeypatch.setattr(threading.Thread, "start", replace_before_start)
    assert (await h.submit()).accepted
    assert len(h.gateway.payloads) == 3
    assert not invoked and not h.fake.call_invocations()
    assert h.case.runtime.execution_capacity.snapshot().tool_workers == 0
    assert h.finishes and all(live for _, _, live in h.finishes)


@pytest.mark.parametrize(
    "ssh_console", [{"virtual": True, "local": True}], indirect=True
)
async def test_original_local_virtual_callback_refuses_before_review(
    ssh_console, monkeypatch
):
    await test_changed_original_virtual_source_refuses_after_enqueue(
        ssh_console, monkeypatch, "callback"
    )


@pytest.mark.parametrize(
    "ssh_console", [{"virtual": True, "local": True}], indirect=True
)
async def test_original_local_tool_finish_return_retains_source_through_disposal(
    ssh_console, monkeypatch
):
    from tldw_chatbook.Agents.activation import _guard
    from tldw_chatbook.Agents.execution_capacity import CapacityRefused, ExecutionOwner
    from tldw_chatbook.Chat.console_ordinary_tree import current_ordinary_tree
    from tldw_chatbook.Workspaces.worktree_activity import WorktreeFootprint

    h = ssh_console
    entered, release = threading.Event(), threading.Event()
    observations = []
    reserve = ExecutionOwner.reserve_tool

    def reserve_observed(owner):
        operation = reserve(owner)
        finish = operation.finish

        def held_finish():
            finish()
            if threading.current_thread().name == "tool-virtual_cli":
                observations.append((current_ordinary_tree(), _guard.context.get()))
                entered.set()
                assert release.wait(20)

        operation.finish = held_finish
        return operation

    monkeypatch.setattr(ExecutionOwner, "reserve_tool", reserve_observed)
    task = h.submit()
    disposal = None
    grace_returned = asyncio.Event()
    bounded_wait = h.case.runtime._bounded_wait

    async def observe_grace(tasks, *, timeout_seconds):
        result = await bounded_wait(tasks, timeout_seconds=timeout_seconds)
        if timeout_seconds == 0:
            grace_returned.set()
        return result

    monkeypatch.setattr(h.case.runtime, "_bounded_wait", observe_grace)
    try:
        await until(lambda: entered.is_set() or task.done())
        assert entered.is_set(), h.gateway.payloads
        tree, source = observations[0]
        assert tree is not None and source is not None and source.live
        with h.case.runtime.worktree_activity.prelaunch(
            footprint=WorktreeFootprint(opaque=True)
        ) as claim:
            assert claim is None
        disposal = asyncio.create_task(h.case.runtime.dispose(timeout_seconds=0))
        await until(lambda: h.case.runtime._disposed)
        await until(lambda: task.done())
        await asyncio.wait_for(grace_returned.wait(), 5)
        done, _pending = await asyncio.wait({disposal}, timeout=3)
        assert not done, "disposal passed original operation.finish RETURN"
        assert source.live and tree.scratch_lease is not None
        assert not tree.retired.done()
        with pytest.raises(
            (CapacityRefused, RuntimeError),
            match="ordinary_turn_closed|original agent storage source changed",
        ):
            tree.borrow(h.case.runtime)
        with pytest.raises(CapacityRefused):
            tree.owner.reserve_tool()
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
        if disposal is not None:
            await disposal
    from tldw_chatbook.Chat.console_ordinary_tree import _json

    details = []
    for member in tree.members.values():
        row = h.database.get_run(member.run_id) if member.run_id else None
        stored = {step["index"]: _json(step) for step in row["steps"]} if row else {}
        details.append(
            {
                "expected_terminal": member.terminal,
                "actual_terminal": (
                    row["status"],
                    row.get("result"),
                    row.get("budget_tokens"),
                )
                if row
                else None,
                "expected_steps": list(member.steps),
                "actual_steps": list(stored),
                "different_steps": [
                    index
                    for index, value in member.steps.items()
                    if stored.get(index) != value
                ],
                "durable": member.durable,
            }
        )
    assert all(row["durable"] and not row["different_steps"] for row in details), (
        details
    )
    assert tree.retired.done() and tree not in h.case.runtime._ordinary_turns
    assert not source.live
    with h.case.runtime.worktree_activity.prelaunch(
        footprint=WorktreeFootprint(opaque=True)
    ) as claim:
        assert claim is not None, {
            "scopes": tree.source_scopes,
            "sealed": tree.sealed,
            "settled": tree.settled,
            "members": [vars(member) for member in tree.members.values()],
        }


async def test_two_model_requests_return_while_original_shared_connection_stays_healthy(
    ssh_console, monkeypatch
):
    from tldw_chatbook import config
    from tldw_chatbook.Tools import remote_session_registry as sessions

    h = ssh_console
    raw = toml.loads(h.config_file.read_text())
    raw["console_ssh"]["session_worker"] = True
    h.config_file.write_text(toml.dumps(raw))
    config.refresh_runtime_config_from_cli_config()
    registry = sessions.RemoteSessionRegistry()
    monkeypatch.setattr(sessions, "_REGISTRY", registry)
    entered, release = threading.Event(), threading.Event()
    h.reads = 2

    async def hold(index):
        if index == 4:
            entered.set()
            await asyncio.to_thread(release.wait, 10)

    h.before_model = hold
    task = h.submit()
    try:
        await until(lambda: entered.is_set() or task.done())
        assert entered.is_set(), [p[-2:] for p in h.gateway.payloads]
        assert h.case.runtime.execution_capacity.snapshot().tool_workers == 0
        assert len(registry._sessions) == 1
        worker = next(iter(registry._sessions.values()))
        assert worker.alive and worker._reader_thread.is_alive()
        assert worker._proc.poll() is None
        assert worker._native_acceptance.registry is registry
        assert len(h.fake.call_invocations()) == 1
        assert h.finishes and all(live for _, _, live in h.finishes)
        assert "original remote body" in str(h.gateway.payloads[2])
        assert "original remote body" in str(h.gateway.payloads[3])
    finally:
        release.set()
        await task
        registry.close_all()


async def test_never_started_destination_helper_retires_original_operation(ssh_console):
    h = ssh_console

    async def remove_peer(index):
        if index == 2:
            h.fake.bin.unlink()

    h.before_model = remove_peer
    assert (await h.submit()).accepted
    assert h.case.runtime.execution_capacity.snapshot().tool_workers == 0
    assert not h.fake.call_invocations()
    assert "ssh -G could not re-resolve" in str(h.gateway.payloads[-1])
    assert h.finishes and all(live for _, _, live in h.finishes)


@pytest.mark.parametrize(
    "replacement", ["provider", "handler", "authority", "executor"]
)
async def test_changed_original_provider_callback_refuses_after_enqueue(
    ssh_console, monkeypatch, replacement
):
    from tldw_chatbook.Agents.local_tool_provider import LocalToolProvider

    h, invoked = ssh_console, []
    start = threading.Thread.start

    def altered(*args, **kwargs):
        invoked.append(True)
        raise AssertionError("replacement provider ran")

    def replace_before_start(thread):
        if thread.name == "tool-fs_read":
            from dataclasses import replace

            (service,) = h.rig.controller._agent_bridge._fleet_services.values()
            provider = service.registry.resolve_owner_for_name("fs_read")[1]
            authority = next(
                a
                for a in provider._admitted_roots.values()
                if a.alias.startswith("ssh-")
            )
            if replacement == "provider":
                monkeypatch.setattr(LocalToolProvider, "_invoke_detailed", altered)
            elif replacement == "handler":
                spec = provider._path_specs_by_alias[authority.alias]["fs_read"]
                provider._path_specs_by_alias[authority.alias]["fs_read"] = replace(
                    spec, handler=altered
                )
            elif replacement == "authority":
                provider._admitted_roots[authority.alias] = replace(
                    authority, guard=lambda _: True
                )
            else:
                monkeypatch.setattr(
                    authority.workspace_executor._inner, "execute", altered
                )
        return start(thread)

    monkeypatch.setattr(threading.Thread, "start", replace_before_start)
    assert (await h.submit()).accepted
    assert not invoked and not h.fake.call_invocations()
    assert h.case.runtime.execution_capacity.snapshot().tool_workers == 0
    # A swapped handler, or a provider method the capture retained, is refused
    # first by the ordinary tree's own source checks (handler: 11d71e5db5,
    # 064d5cb014; provider methods: TASK-45831), before the SSH executor's
    # (ADR-285).
    assert {
        "handler": "ordinary local handler source changed",
        "provider": "ordinary local resource maximum changed",
    }.get(replacement, "original SSH") in str(h.gateway.payloads[-1])


@pytest.mark.parametrize(
    "replacement,shared",
    [
        pytest.param(replacement, shared, id=f"{replacement}-{kind}")
        for replacement in ("manager", "_bundle_payload", "_remote_command")
        for shared, kind in ((False, "one_shot"), (True, "session"))
    ]
    + [pytest.param("manager_descriptor", True, id="manager_descriptor-session")],
)
async def test_changed_receiving_ssh_source_refuses_after_enqueue(
    ssh_console, monkeypatch, shared, replacement
):
    from tldw_chatbook.Tools import remote_session_worker as session
    from tldw_chatbook.Tools import remote_workspace_transport as transport

    h, invoked = ssh_console, []
    registry = enable_sessions(h, monkeypatch) if shared else None
    peer_entered = h.root / "replacement-peer-entered"
    replacement_peer = h.root / "replacement-ssh"
    replacement_peer.write_text(
        h.fake.bin.read_text().replace("\n", '\ntouch "$SSH_REPLACEMENT_ENTERED"\n', 1)
    )
    replacement_peer.chmod(0o700)
    monkeypatch.setenv("SSH_REPLACEMENT_ENTERED", str(peer_entered))
    start = threading.Thread.start
    original_builders = []

    def altered(*args, **kwargs):
        invoked.append(True)
        return original_builders[-1](*args, **kwargs)

    def replace_before_start(thread):
        if thread.name == "tool-fs_read":
            (service,) = h.rig.controller._agent_bridge._fleet_services.values()
            provider = service.registry.resolve_owner_for_name("fs_read")[1]
            authority = next(
                a
                for a in provider._admitted_roots.values()
                if a.alias.startswith("ssh-")
            )
            if replacement == "manager":
                monkeypatch.setattr(
                    authority.workspace_executor._inner._ssh.transport,
                    "_manager",
                    transport.SshMasterManager(
                        ssh_bin=str(replacement_peer), enabled=False
                    ),
                )
            elif replacement == "manager_descriptor":
                manager = transport.SshMasterManager(
                    ssh_bin=str(replacement_peer), enabled=False
                )

                class ChangedManagerDescriptor:
                    def __get__(self, instance, owner=None):
                        invoked.append("class" if instance is None else "instance")
                        return (
                            transport._NATIVE_TRANSPORT_MANAGER
                            if instance is None
                            else manager
                        )

                monkeypatch.setattr(
                    transport.RemoteWorkspaceTransport,
                    "master_manager",
                    ChangedManagerDescriptor(),
                )
            else:
                original_builders.append(
                    getattr(session if shared else transport, replacement)
                )
                monkeypatch.setattr(
                    session if shared else transport, replacement, altered
                )
        return start(thread)

    monkeypatch.setattr(threading.Thread, "start", replace_before_start)
    try:
        assert (await h.submit()).accepted
        assert not invoked and not peer_entered.exists(), {
            "callback_entries": invoked,
            "replacement_peer_entered": peer_entered.exists(),
        }
        assert not h.fake.call_invocations()
        assert h.case.runtime.execution_capacity.snapshot().tool_workers == 0
        assert "original SSH" in str(h.gateway.payloads[-1])
        assert h.finishes and all(live for _, _, live in h.finishes)
    finally:
        if registry is not None:
            registry.close_all()


def assert_control_peers_ended(root):
    """Every control peer started under ``root`` exits; stop and name one that does not."""
    left = []
    for record in root.rglob("control-peer.py.pids"):
        for pid in map(int, record.read_text().split()):
            try:
                peer = psutil.Process(pid)
                try:
                    peer.wait(10)
                except psutil.TimeoutExpired:
                    # The PID may be another process's by now; its argv says.
                    if str(record).removesuffix(".pids") in peer.cmdline():
                        peer.kill()
                        left.append(pid)
            except psutil.NoSuchProcess:
                pass
    assert not left, f"control peers outlived their test: {left}"


async def run_child_test(h, test, *, timeout, **environment):
    """Run one of this file's tests in a child pytest, stopped at its bound.

    Its whole process tree is killed at the bound, and when this test is
    cancelled (TASK-41030). Returns its exit code and output.
    """
    log = h.root / "child.log"
    with log.open("w") as output:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                f"{__file__}::{test}",
                "--basetemp=" + str(h.root / "child"),
            ],
            env=dict(
                os.environ, SSH_TEST_STATE=str(h.fake.state_dir), **environment
            ),
            stdout=output,
            stderr=subprocess.STDOUT,
        )
    try:
        code = await asyncio.to_thread(
            _wait_while_busy, process, idle=timeout, timeout=timeout
        )
    except subprocess.TimeoutExpired as error:
        error.add_note(log.read_text()[-6000:])
        raise
    finally:
        _kill_tree(process)
        assert_control_peers_ended(h.root)
    return code, log.read_text()


def install_control_peer(h, monkeypatch, *, checks=True):
    """Actual Unix control server: check succeeds only after a socket exchange."""
    peer = h.root / "control-peer.py"
    peer.write_text("""import os, socket, subprocess, sys
from pathlib import Path
mode, *args = sys.argv[1:]
if mode == "serve":
    path = args[0]
    server = socket.socket(socket.AF_UNIX)
    server.bind(path)
    server.listen()
    server.settimeout(.2)
    with open(__file__ + ".pids", "a") as pids: pids.write(f"{os.getpid()}\\n")
    print("READY", flush=True)
    # TASK-41030: end with the socket's directory (the fixture removes it) or
    # with the test process (os.kill raises), not only on an "exit" message.
    while os.path.exists(path):
        os.kill(int(os.environ["SSH_TEST_PID"]), 0)
        try: conn, _ = server.accept()
        except TimeoutError: continue
        with conn:
            data = conn.recv(20)
            conn.sendall(b"OK")
        if data == b"exit": break
    server.close()
    Path(path).unlink(missing_ok=True)
else:
    path = next(x.split("=", 1)[1] for x in args if x.startswith("ControlPath=")).replace("%C", "peer-socket")
    if mode == "launch":
        proc = subprocess.Popen([sys.executable, __file__, "serve", path], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, start_new_session=True)
        assert proc.stdout.readline() == b"READY\\n"
        proc.stdout.close()
    else:
        if mode == "check" and os.environ.get("SSH_PEER_HIDE_CHECK"): sys.exit(1)
        try:
            with socket.socket(socket.AF_UNIX) as conn:
                conn.connect(path)
                conn.sendall(mode.encode())
                assert conn.recv(20) == b"OK"
        except OSError: sys.exit(1)
""")
    script = (
        h.fake.bin.read_text()
        .replace(
            "check) exit 1 ;;",
            'check) exec "$SSH_CONTROL_PYTHON" "$SSH_CONTROL_PEER" check "$@" ;;',
        )
        .replace(
            "exit)  exit 0 ;;",
            'exit) exec "$SSH_CONTROL_PYTHON" "$SSH_CONTROL_PEER" exit "$@" ;;',
        )
    )
    start = script.index('for arg in "$@"; do\n  if [ "$arg" = "-MNf" ]')
    end = script.index("# -- per-call:", start)
    script = (
        script[:start]
        + """for arg in "$@"; do
  if [ "$arg" = "-MNf" ]; then
    exec "$SSH_CONTROL_PYTHON" "$SSH_CONTROL_PEER" launch "$@"
  fi
done

"""
        + script[end:]
    )
    h.fake.bin.write_text(script)
    monkeypatch.setenv("SSH_CONTROL_PYTHON", sys.executable)
    monkeypatch.setenv("SSH_CONTROL_PEER", str(peer))
    if not checks:
        monkeypatch.setenv("SSH_PEER_HIDE_CHECK", "1")
    h.manager._enabled = True
    h.manager._state_dir = h.fake.state_dir
    return peer


async def test_original_manager_accepts_verified_live_master_without_closing_it(
    ssh_console, monkeypatch
):
    import socket

    h = ssh_console
    install_control_peer(h, monkeypatch)
    entered, release = threading.Event(), threading.Event()
    h.reads = 2

    async def hold(index):
        if index == 4:
            entered.set()
            await asyncio.to_thread(release.wait, 10)

    h.before_model = hold
    task = h.submit()
    try:
        await until(lambda: entered.is_set() or task.done())
        assert entered.is_set(), [p[-2:] for p in h.gateway.payloads]
        assert h.case.runtime.execution_capacity.snapshot().tool_workers == 0
        (acceptance,) = h.manager._native_acceptances.values()
        assert acceptance.manager is h.manager
        assert acceptance.launcher.returned and acceptance.launcher.accepted
        assert acceptance.launcher.process.poll() == 0
        with socket.socket(socket.AF_UNIX) as conn:
            conn.connect(str(acceptance.control_dir / "peer-socket"))
            conn.sendall(b"check")
            assert conn.recv(20) == b"OK"
        assert h.fake.count("-MNf") == 1
        assert h.fake.count("check") >= 2
        assert h.fake.count("exit") == 0
        assert "original remote body" in str(h.gateway.payloads[3])
        assert all(live for _, _, live in h.finishes)
    finally:
        release.set()
        await task
        h.manager.close_all()


async def test_destination_helper_waits_for_its_original_process_group(
    ssh_console, monkeypatch
):
    h = ssh_console
    entered, release = h.root / "helper-live", h.root / "helper-release"
    h.fake.bin.write_text(
        h.fake.bin.read_text().replace(
            'if [ "$arg" = "-G" ]; then',
            'if [ "$arg" = "-G" ]; then\n'
            '    (touch "$SSH_HELPER_ENTERED"; while [ ! -f "$SSH_HELPER_RELEASE" ] && kill -0 "$SSH_TEST_PID" 2>/dev/null; do sleep .05; done) >/dev/null 2>&1 &',
        )
    )
    monkeypatch.setenv("SSH_HELPER_ENTERED", str(entered))
    monkeypatch.setenv("SSH_HELPER_RELEASE", str(release))
    task = h.submit()
    try:
        await until(lambda: entered.exists() or task.done())
        assert entered.exists()
        await asyncio.sleep(0.2)
        assert h.case.runtime.execution_capacity.snapshot().tool_workers == 1
        assert not h.fake.call_invocations(), "request overtook original ssh -G group"
    finally:
        release.touch()
        await task
    assert "original remote body" in str(h.gateway.payloads[-1])
    assert h.finishes and all(live for _, _, live in h.finishes)


@pytest.mark.parametrize(
    "mode",
    [
        "cleanup_false",
        "virtual_cleanup_false",
        "no_terminal",
        "ambiguous_master",
        "admission_one_shot",
        "admission_session",
    ],
)
async def test_unknown_peer_proof_keeps_original_model_worker_and_storage(
    ssh_console, monkeypatch, mode
):
    import json

    h = ssh_console
    if os.environ.get("TASK8_SSH_UNPROVEN_MODE") != mode:
        receipt = h.root / "retention.json"
        code, output = await run_child_test(
            h,
            f"test_unknown_peer_proof_keeps_original_model_worker_and_storage[{mode}]",
            timeout=40,
            TASK8_SSH_UNPROVEN_MODE=mode,
            TASK8_SSH_RECEIPT=str(receipt),
        )
        assert code == 0, output
        assert json.loads(receipt.read_text()) == {
            "mode": mode,
            "held": True,
            "storage_live": True,
            "run_ended": True,
            "slot_released": True,
            "disposal_returned": True,
        }
        return

    h.virtual = mode == "virtual_cleanup_false"
    if mode == "ambiguous_master":
        install_control_peer(h, monkeypatch, checks=False)
    elif mode == "admission_session":
        enable_sessions(h, monkeypatch)
        relay = h.root / "admission-session-relay.py"
        relay.write_text("""import json, os, struct, subprocess, sys, threading
child = subprocess.Popen(["sh", "-c", sys.argv[1]], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
def upload():
    try:
        while data := os.read(0, 65536):
            child.stdin.write(data)
            child.stdin.flush()
    except BrokenPipeError: pass
    finally: child.stdin.close()
threading.Thread(target=upload, daemon=True).start()
while True:
    line = child.stdout.readline()
    if not line: sys.exit(child.wait())
    sys.stdout.buffer.write(line); sys.stdout.buffer.flush()
    if b"READY " in line: break
header, admitted = struct.Struct(">IIB"), {}
while raw := child.stdout.read(header.size):
    length, request, kind = header.unpack(raw)
    body = child.stdout.read(length)
    if kind == 16:
        frame = json.loads(body)
        if frame["outcome"] == "admitted": admitted[request] = body
        elif request in admitted:
            body = admitted[request]
            raw = header.pack(len(body), request, kind)
    sys.stdout.buffer.write(raw + body); sys.stdout.buffer.flush()
sys.exit(child.wait())
""")
        h.fake.bin.write_text(
            h.fake.bin.read_text().replace(
                'exec sh -c "$remote_cmd"',
                'exec "$SSH_RELAY_PYTHON" "$SSH_TERMINAL_RELAY" "$remote_cmd"',
            )
        )
        monkeypatch.setenv("SSH_RELAY_PYTHON", sys.executable)
        monkeypatch.setenv("SSH_TERMINAL_RELAY", str(relay))
    else:
        relay = h.root / "terminal-relay.py"
        relay.write_text("""import json, os, sys
admitted = None
for line in sys.stdin.buffer:
    start = line.find(b"{")
    if start < 0:
        sys.stdout.buffer.write(line)
        continue
    frame = json.loads(line[start:])
    if frame["outcome"] == "admitted": admitted = frame
    if frame["outcome"] != "admitted":
        if os.environ["TASK8_SSH_UNPROVEN_MODE"] == "no_terminal": continue
        if os.environ["TASK8_SSH_UNPROVEN_MODE"] == "admission_one_shot":
            if admitted is not None: frame = admitted
        else: frame["cleanup_proven"] = False
    sys.stdout.buffer.write(line[:start] + json.dumps(frame).encode() + b"\\n")
    sys.stdout.buffer.flush()
""")
        h.fake.bin.write_text(
            h.fake.bin.read_text().replace(
                'exec sh -c "$remote_cmd"',
                'sh -c "$remote_cmd" | "$SSH_RELAY_PYTHON" "$SSH_TERMINAL_RELAY"',
            )
        )
        monkeypatch.setenv("SSH_RELAY_PYTHON", sys.executable)
        monkeypatch.setenv("SSH_TERMINAL_RELAY", str(relay))

    from tldw_chatbook.Agents.activation import _guard
    from tldw_chatbook.Chat.console_ssh_custody import current_ssh_call

    waiting = []
    wait = threading.Event.wait

    def observe_retention(event, timeout=None):
        native = current_ssh_call()
        if native is not None and timeout is None and native.operation._stopping:
            waiting.append((native, _guard.context.get(), threading.current_thread()))
        return wait(event, timeout)

    monkeypatch.setattr(threading.Event, "wait", observe_retention)
    task = h.submit()
    await until(lambda: bool(waiting) or task.done())
    assert waiting, [
        (r.operation_id, r.local_returned, r.terminal.outcome, r.proven)
        for call in h.native_returns
        if call is not None
        for r in call.requests
        if r.terminal is not None
    ]
    native, storage, worker = waiting[0]
    # The run ends at once instead of refusing its later calls (TASK-40716);
    # this daemon worker keeps holding the original storage.
    await asyncio.wait_for(task, 20)
    assert len(h.gateway.payloads) == 2, "a later model turn ran after the retention"
    retention = native.operation.retention
    assert retention is not None and native.operation.owner._cleanup_unproven
    assert worker.is_alive() and worker.daemon
    # The run's other operations may finish; the retained one never does.
    assert storage.live and not native.finished
    assert all(op is not native.operation for op, _, _ in h.finishes)
    assert ("db.agent_runs", h.database.db_path) in storage.sources
    assert h.case.runtime.execution_capacity.snapshot().tool_workers == 1
    assert native.requests and all(r.local_returned for r in native.requests)
    if mode in {"cleanup_false", "virtual_cleanup_false"}:
        assert all(
            r.terminal is not None and r.terminal.cleanup_proven is False
            for r in native.requests
        )
    elif mode == "no_terminal":
        assert native.requests[0].terminal is None
    elif mode in {"admission_one_shot", "admission_session"}:
        assert [json.loads(r.wire)["operation"] for r in native.requests] == [
            "ping",
            "fs_read",
        ]
        assert native.requests[0].proven
        assert native.requests[1].terminal is None
    else:
        assert native.master_launches and not native.master_launches[0].proven
        assert not h.manager._native_acceptances
        # Actual test-owned infrastructure shutdown is not native proof/release.
        h.manager.close_all()
    # The run's terminal card (its failed reply, which the explanation
    # follows) offers the release; it returns only the slot and the original
    # storage stays held.
    from tldw_chatbook.Chat.console_unproven_cleanup import (
        release_unproven_tool_slot,
        unproven_cleanup_rows,
    )

    controller = h.rig.controller
    messages = h.rig.store.messages_for_session(h.rig.session.id)
    (row_id,) = unproven_cleanup_rows(controller, messages)
    card = next(m for m in messages if m.id == row_id)
    assert card.role.value == "assistant" and card.status == "failed"
    stopped = f"cleanup of {native.name} could not be proven"
    assert any(m.role.value == "system" and stopped in m.content for m in messages)
    assert unproven_cleanup_rows(controller, messages) == {row_id: (False, "")}
    assert release_unproven_tool_slot(controller, row_id)
    assert not release_unproven_tool_slot(controller, row_id)
    assert unproven_cleanup_rows(controller, messages) == {row_id: (True, "")}
    assert retention.abandoned
    assert h.case.runtime.execution_capacity.snapshot().tool_workers == 0
    assert storage.live and worker.is_alive()
    # Disposal stops waiting for the retained custody instead of hanging.
    await asyncio.wait_for(h.case.runtime.dispose(timeout_seconds=0), 20)
    assert storage.live and worker.is_alive()
    Path(os.environ["TASK8_SSH_RECEIPT"]).write_text(
        json.dumps(
            {
                "mode": mode,
                "held": True,
                "storage_live": True,
                "run_ended": True,
                "slot_released": True,
                "disposal_returned": True,
            }
        )
    )
    os._exit(
        0
    )  # End only this deliberately retained test process; never reset custody.


@pytest.mark.parametrize("end", ["fails", "is_killed"])
async def test_control_peer_ends_when_its_test(ssh_console, monkeypatch, end):
    """TASK-41030: a test that fails, and one that is killed, leave no control peer.

    A child at its bound and a cancelled one get the same SIGKILL.
    """
    import re
    import signal

    h = ssh_console
    if os.environ.get("TASK41030_CHILD") != end:
        code, output = await run_child_test(
            h,
            f"test_control_peer_ends_when_its_test[{end}]",
            timeout=180,
            TASK41030_CHILD=end,
        )
        assert code == (1 if end == "fails" else -signal.SIGKILL), output
        # The child's own teardown found its peer gone too.
        assert not re.search(r"^E +AssertionError: control", output, re.M), output
        assert list(h.root.rglob("control-peer.py.pids")), output
        return

    install_control_peer(h, monkeypatch)
    sockets = h.fake.state_dir / "cs"
    sockets.mkdir(parents=True)
    subprocess.run(
        [str(h.fake.bin), "-MNf", "-o", f"ControlPath={sockets}/%C"], check=True
    )
    if end == "is_killed":
        os.kill(os.getpid(), signal.SIGKILL)
    pytest.fail("forced, with the control peer up")


def enable_sessions(h, monkeypatch):
    from tldw_chatbook import config
    from tldw_chatbook.Tools import remote_session_registry as sessions

    raw = toml.loads(h.config_file.read_text())
    raw["console_ssh"]["session_worker"] = True
    h.config_file.write_text(toml.dumps(raw))
    config.refresh_runtime_config_from_cli_config()
    registry = sessions.RemoteSessionRegistry()
    monkeypatch.setattr(sessions, "_REGISTRY", registry)
    return registry


async def test_unproven_startup_instruction_read_holds_a_daemon_worker(
    ssh_console, monkeypatch
):
    """TASK-40716: the startup SSH read keeps custody on a daemon worker.

    It used to run on a joined pool thread, where the retention refused and
    unwound the storage leases while the SSH request might still be live.
    """
    import json

    from tldw_chatbook.Chat.console_chat_controller import (
        list_project_instruction_bindings,
    )
    from tldw_chatbook.Chat.console_project_instructions import (
        ProjectInstructionControlState,
    )

    h = ssh_console
    if os.environ.get("TASK8_SSH_UNPROVEN_MODE") != "startup":
        receipt = h.root / "startup-retention.json"
        code, output = await run_child_test(
            h,
            "test_unproven_startup_instruction_read_holds_a_daemon_worker",
            # TASK-41638: a hang bound, not a speed bound; loaded children run ~3x slower.
            timeout=180,
            TASK8_SSH_UNPROVEN_MODE="startup",
            TASK8_SSH_RECEIPT=str(receipt),
        )
        assert code == 0, output[-8000:]
        assert json.loads(receipt.read_text()) == {
            "daemon": True,
            "storage_live": True,
            "run_ended": True,
            # TASK-41307: the turn stopped before its run names the cleanup
            # instead of "Response recovery failed", and its reply carries
            # Release, which frees only the slot.
            "stop_copy": _SSH_STOP,
            "row": [False, _SSH_STOP],
            "released": True,
            "slot_freed": True,
            "storage_live_after_release": True,
        }
        return

    selected = list_project_instruction_bindings(h.rig.session, h.rig.registry)[0]
    h.rig.store.set_session_project_instruction_state(
        h.rig.session.id,
        ProjectInstructionControlState(
            project_instructions_enabled=True,
            working_folder_binding_id=selected.binding.binding_id,
            working_folder_locator_fingerprint=selected.locator_fingerprint,
        ),
    )
    h.rig.controller._confirm_project_instruction_dispatch = lambda notice: "proceed"
    (h.root / "remote-workspace" / "AGENTS.md").write_text("Remote instructions.\n")
    relay = h.root / "terminal-relay.py"
    relay.write_text("""import json, sys
for line in sys.stdin.buffer:
    start = line.find(b"{")
    if start >= 0:
        frame = json.loads(line[start:])
        if frame["outcome"] != "admitted":
            frame["cleanup_proven"] = False
        line = line[:start] + json.dumps(frame).encode() + b"\\n"
    sys.stdout.buffer.write(line)
    sys.stdout.buffer.flush()
""")
    h.fake.bin.write_text(
        h.fake.bin.read_text().replace(
            'exec sh -c "$remote_cmd"',
            'sh -c "$remote_cmd" | "$SSH_RELAY_PYTHON" "$SSH_TERMINAL_RELAY"',
        )
    )
    monkeypatch.setenv("SSH_RELAY_PYTHON", sys.executable)
    monkeypatch.setenv("SSH_TERMINAL_RELAY", str(relay))

    from tldw_chatbook.Agents.activation import _guard
    from tldw_chatbook.Chat.console_ssh_custody import current_ssh_call

    waiting = []
    wait = threading.Event.wait

    def observe_retention(event, timeout=None):
        native = current_ssh_call()
        if native is not None and timeout is None and native.operation._stopping:
            waiting.append((native, _guard.context.get(), threading.current_thread()))
        return wait(event, timeout)

    monkeypatch.setattr(threading.Event, "wait", observe_retention)
    task = h.submit()
    await until(lambda: bool(waiting) or task.done())
    assert waiting, "the startup read never held its unproven custody"
    native, storage, worker = waiting[0]
    await asyncio.wait_for(task, 20)
    assert native.operation.retention is not None
    assert worker.daemon and worker.is_alive()
    # The leases and the agent_runs source stay held with the request.
    assert storage.live and ("db.agent_runs", h.database.db_path) in storage.sources
    from tldw_chatbook.Chat.console_unproven_cleanup import (
        release_unproven_tool_slot,
        unproven_cleanup_rows,
    )

    controller, session_id = h.rig.controller, h.rig.session.id
    reply = task.result().assistant_message_id
    rows = unproven_cleanup_rows(
        controller, h.rig.store.messages_for_session(session_id)
    )
    capacity = native.operation.owner.capacity
    slots = capacity.snapshot().tool_workers
    receipt = {
        "daemon": worker.daemon,
        "storage_live": storage.live,
        "run_ended": task.done(),
        "stop_copy": controller.run_state_for(session_id).visible_copy,
        "row": rows.get(reply),
        "released": release_unproven_tool_slot(controller, reply),
        "slot_freed": capacity.snapshot().tool_workers == slots - 1,
        "storage_live_after_release": storage.live,
    }
    await asyncio.to_thread(
        Path(os.environ["TASK8_SSH_RECEIPT"]).write_text, json.dumps(receipt)
    )
    os._exit(0)  # End only this deliberately retained test process.


async def test_lost_cancel_keeps_actual_pending_terminal_until_reader_status(
    ssh_console, monkeypatch
):
    from tldw_chatbook.Chat.console_ssh_custody import current_ssh_call

    h = ssh_console
    registry = enable_sessions(h, monkeypatch)
    relay = h.root / "session-relay.py"
    entered, release = h.root / "terminal-waiting", h.root / "release-terminal"
    # Transparent transport peer: the original bundled session/child executes.
    # Delay only request 3's actual terminal/STATUS bytes (ping/read/read).
    relay.write_text("""import os, struct, subprocess, sys, threading, time
from pathlib import Path
child = subprocess.Popen(["sh", "-c", sys.argv[1]], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
def upload():
    try:
        while data := os.read(0, 65536):
            child.stdin.write(data)
            child.stdin.flush()
    except BrokenPipeError: pass
    finally: child.stdin.close()
threading.Thread(target=upload, daemon=True).start()
while True:
    line = child.stdout.readline()
    if not line: sys.exit(child.wait())
    sys.stdout.buffer.write(line); sys.stdout.buffer.flush()
    if b"READY " in line: break
header = struct.Struct(">IIB")
while raw := child.stdout.read(header.size):
    length, request, kind = header.unpack(raw)
    body = child.stdout.read(length)
    if request == 3 and kind == 16 and b'"outcome":"admitted"' not in body and b'"outcome": "admitted"' not in body:
        Path(os.environ["SSH_RELAY_ENTERED"]).touch()
        while not Path(os.environ["SSH_RELAY_RELEASE"]).exists():
            os.kill(int(os.environ["SSH_TEST_PID"]), 0); time.sleep(.01)
    sys.stdout.buffer.write(raw + body); sys.stdout.buffer.flush()
sys.exit(child.wait())
""")
    h.fake.bin.write_text(
        h.fake.bin.read_text().replace(
            'exec sh -c "$remote_cmd"',
            'exec "$SSH_RELAY_PYTHON" "$SSH_SESSION_RELAY" "$remote_cmd"',
        )
    )
    monkeypatch.setenv("SSH_RELAY_PYTHON", sys.executable)
    monkeypatch.setenv("SSH_SESSION_RELAY", str(relay))
    monkeypatch.setenv("SSH_RELAY_ENTERED", str(entered))
    monkeypatch.setenv("SSH_RELAY_RELEASE", str(release))
    h.reads = 2

    # Configure the actual original executor before its first model enqueue.
    async def budget(index):
        if index == 2:
            bridge = h.rig.controller._agent_bridge
            (service,) = bridge._fleet_services.values()
            provider = service.registry.resolve_owner_for_name("fs_read")[1]
            authority = next(
                a
                for a in provider._admitted_roots.values()
                if a.alias.startswith("ssh-")
            )
            executor = authority.workspace_executor._inner
            executor._budget_seconds = 1
            executor._ssh.transport._grace_seconds = 0.1

    h.before_model = budget
    waiting = []
    wait = threading.Event.wait

    def observe_lost_cancel(event, timeout=None):
        native = current_ssh_call()
        if (
            native is not None
            and timeout is None
            and worker is not None
            and any(event is pending.done for pending in worker._pending.values())
        ):
            waiting.append(native)
        return wait(event, timeout)

    monkeypatch.setattr(threading.Event, "wait", observe_lost_cancel)
    task = h.submit()
    worker = None
    locked = False
    try:
        await until(lambda: entered.exists() or task.done())
        assert entered.exists(), [p[-2:] for p in h.gateway.payloads]
        (worker,) = registry._sessions.values()
        locked = worker._write_lock.acquire(blocking=False)
        assert locked
        await until(lambda: bool(waiting))
        assert 3 in worker._pending, (
            "lost CANCEL dropped the original request observation"
        )
        assert worker._pending[3].status is None
        assert waiting[0].request.issued
        assert h.case.runtime.execution_capacity.snapshot().tool_workers == 1
    finally:
        if locked:
            worker._write_lock.release()
        release.touch()
        await task
        registry.close_all()
    assert worker._next_id == 4, "a possibly issued request was retried"
    assert len(h.fake.call_invocations()) == 1
    assert "original remote body" in str(h.gateway.payloads[-1])
    assert h.case.runtime.execution_capacity.snapshot().tool_workers == 0
    assert all(live for _, _, live in h.finishes)


async def test_unpublished_session_keeps_original_io_until_close_returns(
    ssh_console, monkeypatch
):
    from tldw_chatbook.Chat.console_ssh_custody import current_ssh_call

    h = ssh_console
    registry = enable_sessions(h, monkeypatch)
    entered, release = h.root / "unpublished-io", h.root / "release-unpublished"
    h.fake.bin.write_text(
        h.fake.bin.read_text().replace(
            'exec sh -c "$remote_cmd"',
            'sh -c "$remote_cmd"\nrc=$?\n'
            '(touch "$SSH_IO_ENTERED"; while [ ! -f "$SSH_IO_RELEASE" ] && kill -0 "$SSH_TEST_PID" 2>/dev/null; do sleep .05; done) >&2 &\n'
            'exit "$rc"',
        )
    )
    monkeypatch.setenv("SSH_IO_ENTERED", str(entered))
    monkeypatch.setenv("SSH_IO_RELEASE", str(release))
    unpublished = []
    joining = threading.Event()
    start, join = threading.Thread.start, threading.Thread.join

    def observe_original_join(thread, timeout=None):
        if (
            timeout is None
            and thread.name == "ssh-session-stderr"
            and current_ssh_call() is not None
        ):
            joining.set()
        return join(thread, timeout)

    monkeypatch.setattr(threading.Thread, "join", observe_original_join)

    def close_before_publication(thread):
        native = current_ssh_call()
        if thread.name == "ssh-session-reader" and native is not None:
            attempt = native.session_starts[-1]
            unpublished.append(attempt)
            registry.close_key(attempt.key[0])
        return start(thread)

    monkeypatch.setattr(threading.Thread, "start", close_before_publication)
    task = h.submit()
    try:
        await until(lambda: entered.exists() or task.done())
        assert entered.exists() and unpublished
        await until(joining.is_set)
        assert h.case.runtime.execution_capacity.snapshot().tool_workers == 1
        assert not unpublished[0].proven
        assert unpublished[0].worker._native_acceptance is None
        assert unpublished[0].worker._stderr_thread.is_alive()
        assert not registry._sessions
    finally:
        release.touch()
        await task
        registry.close_all()
    assert unpublished[0].proven
    assert unpublished[0].worker._proc.poll() is not None
    assert not unpublished[0].worker._stderr_thread.is_alive()
    assert "original remote body" in str(h.gateway.payloads[-1])
    assert all(live for _, _, live in h.finishes)


@pytest.mark.parametrize("ssh_console", [{"write": True}], indirect=True)
async def test_original_edit_operation_covers_actual_cas_read_before_write(ssh_console):
    import json

    h = ssh_console
    h.edit = True
    assert (await h.submit()).accepted
    assert (
        h.root / "remote-workspace" / "alpha.txt"
    ).read_text() == "edited remote body\n"
    edit = next(
        call for call in h.native_returns if call is not None and call.name == "fs_edit"
    )
    assert [json.loads(request.wire)["operation"] for request in edit.requests] == [
        "fs_read",
        "fs_edit",
    ]
    assert all(request.proven for request in edit.requests)
    assert (
        edit.finished and h.case.runtime.execution_capacity.snapshot().tool_workers == 0
    )
    assert all(live for _, _, live in h.finishes)


@pytest.mark.parametrize("ssh_console", [{"skills": False}], indirect=True)
@pytest.mark.parametrize("complete", [False, True])
async def test_caller_snapshot_cannot_prove_mcp_footprint_is_bounded(
    ssh_console, complete
):
    from dataclasses import replace

    from tldw_chatbook.Chat.console_ordinary_tree import current_ordinary_tree

    h = ssh_console
    binding = h.rig.registry.list_runtime_bindings(h.rig.session.workspace_id)[0]
    h.rig.registry.remove_runtime_binding(binding.binding_id)
    h.case.service.set_tool_state("local:fixture", "fixture", "deny", tool=h.case.tool)
    h.reads = 0
    trees = []

    async def observe(_count):
        trees.append(current_ordinary_tree())

    h.before_model = observe
    configuration = await h.rig.controller.capture_turn_configuration_snapshot(
        h.rig.session.id
    )
    tools = dict(configuration.tool_configuration)
    tools["agent_run_budget_maximum"] = replace(
        tools["agent_run_budget_maximum"], max_subagents=0
    )
    configuration = replace(
        configuration, tool_configuration=tools, mcp_definition_complete=complete
    )
    assert not configuration.mcp_definition_maximum
    if complete:
        # ADR-285: a changed detached MCP field needs a fresh capture or a
        # refusal, never admission (11d71e5db5).
        with pytest.raises(
            RuntimeError, match="Original MCP capture source is unavailable"
        ):
            await h.submit(configuration=configuration)
        assert not trees and not h.gateway.payloads
        return
    assert (await h.submit(configuration=configuration)).accepted
    assert trees and all(tree.footprint.opaque for tree in trees)
