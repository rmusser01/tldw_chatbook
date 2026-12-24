"""Selected chat access uses real admission and never dispatches a tool."""

from dataclasses import replace
from types import SimpleNamespace as NS

import pytest

from tldw_chatbook.Chat.console_chat_controller import (
    capture_run_admitted_workspace_roots,
)
from tldw_chatbook.Chat.console_effective_access import (
    AccessRequest,
    RunAccess,
    read_access,
)


@pytest.fixture
def chat(tmp_path, monkeypatch):
    import tldw_chatbook.Chat.console_chat_controller as controller

    monkeypatch.setattr(controller, "_app_remote_binding_status_cache", lambda: None)
    monkeypatch.setattr(controller, "get_cli_setting", lambda *_: True)
    docs = NS(
        binding_id="a",
        label="docs",
        locator=str(tmp_path.resolve()),
        workspace_id="ws",
        status="ready",
        binding_kind="local-filesystem",
        metadata={"exclusions": [{"path": "secret.txt"}]},
    )
    remote = NS(
        binding_id="b",
        label="build",
        locator="ssh://host/private",
        workspace_id="ws",
        status="ready",
        binding_kind="ssh-filesystem",
        metadata={"access": "rw"},
    )
    rows = [docs]
    defaults = NS(tool_policy_profile_id="Research")
    registry = NS(
        list_runtime_bindings=lambda workspace: rows,
        get_runtime_binding=lambda key: docs,
        get_workspace=lambda workspace: NS(assistant_defaults=defaults),
    )
    service = NS(
        get_kill_switch=lambda: False,
        list_session_approvals=lambda *, profile_id: (
            [("tools", "fetch")] if profile_id == "Research" else []
        ),
    )
    app = NS(
        workspace_registry_service=registry,
        unified_mcp_service=service,
        raw_cli_runtime=NS(
            permitted=True, armed=False, model_session_granted=lambda key: key == "chat"
        ),
    )
    state = NS(
        project_instructions_enabled=False,
        working_folder_binding_id=None,
        working_folder_locator_fingerprint=None,
    )
    request = AccessRequest("chat", "ws", state)
    (root,) = capture_run_admitted_workspace_roots(session=request, registry=registry)
    return NS(
        app=app,
        controller=controller,
        docs=docs,
        remote=remote,
        rows=rows,
        defaults=defaults,
        registry=registry,
        service=service,
        state=state,
        request=request,
        root=root,
    )


def test_multiple_bindings_and_selected_folder(chat):
    chat.rows.extend([chat.remote, chat.docs])
    view = read_access(chat.app, chat.request)
    assert "Research · 1 read-only · 1 writable" in view.summary
    assert "docs · Local · read only" in view.details
    assert "build · SSH · writable" in view.details
    assert "Private scratch" in view.details and "workspace" in view.details
    assert "secret.txt" not in repr(view) and "/private" not in repr(view)
    chat.state.project_instructions_enabled = True
    chat.state.working_folder_binding_id = "a"
    chat.state.working_folder_locator_fingerprint = chat.root.locator_fingerprint
    assert "docs (read only)" in read_access(chat.app, chat.request).summary
    chat.state.working_folder_locator_fingerprint = "changed"
    assert "unavailable" in read_access(chat.app, chat.request).summary


def test_run_uses_admission_and_retained_exclusions(chat):
    request = AccessRequest(
        "chat", "ws", chat.state, RunAccess("Research", (chat.root,), True, False)
    )

    def read():
        return read_access(chat.app, request)

    assert not read().changes
    chat.rows.append(chat.remote)
    chat.defaults.tool_policy_profile_id = "Writer"
    chat.docs.metadata["exclusions"].append({"path": "hidden"})
    view = read()
    assert "Research · docs (read only)" in view.summary
    assert "Changes next run" in view.summary
    assert "Current run" in view.changes and "Next run" in view.changes
    assert (
        "Writer" in view.changes
        and "build" in view.changes
        and "build" not in view.details
    )
    assert "2 exclusions" in view.details
    chat.root.exclusions_provider()  # A real tool observes the addition.
    chat.rows.pop()
    chat.defaults.tool_policy_profile_id = "Research"
    chat.docs.metadata["exclusions"].clear()
    view = read()
    assert "2 exclusions" in view.changes and "0 exclusions" in view.changes
    assert "secret.txt" not in repr(view) and "hidden" not in repr(view)
    chat.docs.metadata["exclusions"] = [{"path": "hidden"}, {"path": "secret.txt"}]
    assert not read().changes
    chat.docs.metadata["access"] = "rw"  # live guard requires matching access mode
    assert not chat.root.guard(False)
    assert "writable" in read().changes and "writable" not in read().summary


def test_live_security_and_grants_are_scoped(chat):
    chat.app.raw_cli_runtime.armed = True
    chat.service.get_kill_switch = lambda: True
    view = read_access(chat.app, chat.request)
    assert "Host shell armed" in view.summary and "Model tools off" in view.summary
    assert "Virtual CLI" in view.details and "beyond" in view.details
    assert "fetch" in view.details and "profile Research" in view.details
    assert "until" in view.details and "this chat" in view.details
    other = read_access(chat.app, AccessRequest("other", "ws", chat.state))
    assert "Host shell grant" not in other.details


def test_unavailable_is_not_empty_or_default(chat):
    chat.registry.get_workspace = lambda _: None
    chat.registry.list_runtime_bindings = lambda _: 1 / 0
    view = read_access(NS(workspace_registry_service=chat.registry), chat.request)
    assert "default" not in view.summary and "scratch only" not in view.summary
    assert "unavailable" in view.summary and "unavailable" in view.details
    assert "division" not in repr(view)


def test_display_never_recovers_or_rewrites_corrupt_permissions(tmp_path, chat):
    from tldw_chatbook.MCP.permission_store import MCPPermissionStore

    path = tmp_path / "permissions.json"
    path.write_text("broken")
    store = MCPPermissionStore(path)
    chat.service.permission_store = store
    chat.service.get_kill_switch = store.get_kill_switch
    view = read_access(chat.app, chat.request)
    assert "kill switch · unavailable" in view.details
    assert path.read_text() == "broken"
    assert not list(tmp_path.glob("*.bak"))


def test_unselected_folderless_chat_and_direct_reply(chat):
    chat.state.project_instructions_enabled = True
    chat.rows.clear()
    assert "private scratch only" in read_access(chat.app, chat.request).summary
    chat.rows.append(chat.docs)
    request = AccessRequest("chat", "ws", chat.state, agent_enabled=False)
    view = read_access(chat.app, request)
    assert "Local tools off" in view.summary
    assert "Virtual CLI · off" in view.details


def test_armed_shell_off_by_policy(chat, tmp_path):
    from tldw_chatbook.MCP.permission_store import MCPPermissionStore

    store = MCPPermissionStore(tmp_path / "permissions.json")
    store.set_tool_state("local:__local__", "shell_exec", "deny")
    chat.service.permission_store = store
    chat.app.raw_cli_runtime.armed = True
    view = read_access(chat.app, chat.request)
    assert "Host shell armed" in view.summary
    assert "model access off" in view.details
    assert "default" in view.details


def test_disabled_ssh_and_unchanged_immediate_restrictions(chat, monkeypatch):
    chat.rows.append(chat.remote)
    cache = NS(status=lambda _: "BLOCKED", identity_for=lambda _: None)
    monkeypatch.setattr(
        chat.controller, "_app_remote_binding_status_cache", lambda: cache
    )
    request = AccessRequest(
        "chat", "ws", chat.state, RunAccess("Research", (chat.root,), True, False)
    )
    chat.service.get_kill_switch = lambda: True
    view = read_access(chat.app, request)
    assert "build" not in repr(view)
    assert "Model tools off" in view.summary
    assert "Virtual CLI · off" in view.details
    assert not view.changes


def test_selected_snapshot_keeps_admitted_exclusions_before_first_tool_call(chat):
    controller = chat.controller
    (item,) = controller.list_project_instruction_bindings(chat.request, chat.registry)
    snapshot = controller._project_binding_snapshot(item, workspace_id="ws")
    selected = controller._project_selection_from_snapshot(snapshot)
    chat.state.project_instructions_enabled = True
    chat.state.working_folder_binding_id = "a"
    chat.state.working_folder_locator_fingerprint = item.locator_fingerprint
    (root,) = capture_run_admitted_workspace_roots(
        session=chat.request, registry=chat.registry, project_selection=selected
    )
    chat.docs.metadata["exclusions"].clear()
    request = AccessRequest(
        "chat",
        "ws",
        chat.state,
        RunAccess("Research", (root,), True, False, selected=True),
    )
    view = read_access(chat.app, request)
    assert "1 exclusion" in view.details and "0 exclusions" in view.changes
    assert "secret.txt" not in repr(view)
    assert len(root.exclusions_provider()) == 1


def test_permissions_link_targets_the_grant_profile_and_virtual_respects_off(
    chat, tmp_path
):
    from tldw_chatbook.MCP.permission_store import MCPPermissionStore
    from tldw_chatbook.UI.Screens.settings_tools_hub import (
        parse_tools_navigation_context,
    )

    store = MCPPermissionStore(tmp_path / "permissions.json")
    store.ensure_profile("Research")
    store.set_server_default("local:__virtual_cli__", "deny", profile_id="Research")
    chat.service.permission_store = store
    view = read_access(chat.app, chat.request)
    assert "Virtual CLI · off" in view.details
    target = parse_tools_navigation_context(view.permissions_context())
    assert target["tool_policy_profile_id"] == "Research"
    assert target["mode"] == "permissions"


def test_steady_polls_reuse_policy_but_follow_changes(chat, tmp_path, monkeypatch):
    from tldw_chatbook.Chat.console_effective_access import AccessPolicyReader
    from tldw_chatbook.MCP.permission_store import MCPPermissionStore

    store = MCPPermissionStore(tmp_path / "permissions.json")
    chat.service.permission_store = store
    reader = AccessPolicyReader()
    reads = []
    original = store.read_snapshot_strict

    def counted():
        reads.append(1)
        return original()

    monkeypatch.setattr(store, "read_snapshot_strict", counted)

    def poll():
        return read_access(chat.app, chat.request, policy_reader=reader)

    assert "Model-tool kill switch · off" in poll().details
    chat.app.raw_cli_runtime.armed = True
    chat.service.list_session_approvals = lambda **kw: []
    assert "Host shell armed" in poll().summary
    assert "No profile grants" in poll().details
    assert len(reads) == 1
    store.set_kill_switch(True)
    assert "Model tools off" in poll().summary
    store.path.write_text("{broken")
    assert "Model-tool kill switch · unavailable" in poll().details
    store.path.unlink()
    assert "Model-tool kill switch · off" in poll().details


def test_request_tools_distinguishes_idle_direct_unknown_and_off(chat):
    def details(run=None, enabled=True):
        request = replace(chat.request, run=run, agent_enabled=enabled)
        return read_access(chat.app, request).details

    assert "Agent runtime · on" in details()
    assert "selected on send" in details()
    assert "Agent runtime · off" in details(enabled=False)
    assert "Agent runtime · unavailable" in details(enabled=None)
    run = RunAccess("Research", (), False, False)
    assert "Direct reply" in details(replace(run, direct=True))
    assert "Tools unavailable" in details(run)
    offered = replace(run, offered=(("spawn_subagent",), ("private_tool",)))
    assert "private_tool" in details(offered)
    chat.service.get_kill_switch = lambda: True
    assert "Model tools off" in details(offered)
    assert "private_tool" not in details(offered)
    chat.service.get_kill_switch = lambda: None
    assert "spawn_subagent" not in details(offered)


def test_character_chat_never_promises_tools(chat):
    """Character chats always get a direct reply, now and on the next send."""
    session = NS(
        id="chat",
        workspace_id="ws",
        project_instruction_state=chat.state,
        assistant_kind="character",
    )
    owner = NS(
        _run_access={},
        _chat_create_session_grants={},
        _agent_runtime_enabled=True,
        _agent_bridge=object(),
    )

    def view():
        request = chat.controller.ConsoleChatController.access_request_for(
            owner, session, 0
        )
        return read_access(chat.app, request)

    idle = view()
    assert "Local tools off" in idle.summary and "docs" not in repr(idle)
    assert "Agent runtime · off" in idle.details
    assert "selected on send" not in idle.details
    owner._run_access["chat"] = RunAccess(
        "Research", (), False, False, local=False, direct=True
    )
    running = view()
    assert "Direct reply" in running.details
    assert not running.changes and "Changes next run" not in running.summary
    session.assistant_kind = "generic"
    owner._run_access.clear()
    assert "selected on send" in view().details
