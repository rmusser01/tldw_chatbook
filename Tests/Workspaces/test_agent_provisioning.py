"""Provisioner: convenience auto-create is reference-backed and non-fatal."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

from loguru import logger

from tldw_chatbook.Character_Chat.local_character_persona_service import (
    LocalCharacterPersonaService,
)
from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
from tldw_chatbook.MCP.hub_tool_catalog import local_tools_from_record
from tldw_chatbook.MCP.local_control_service import LocalMCPControlService
from tldw_chatbook.MCP.local_store import LocalExternalMCPProfile, LocalMCPStore
from tldw_chatbook.MCP.permission_store import MCPPermissionStore
from tldw_chatbook.MCP.unified_control_plane_service import (
    UnifiedMCPControlPlaneService,
)
from tldw_chatbook.Tool_Packs.catalog_snapshot import PermissionInventoryRegistry
from tldw_chatbook.Tool_Packs.service import ToolPackService
from tldw_chatbook.Workspaces.agent_provisioning import (
    WorkspaceAgentProvisioner,
    run_workspace_agent_backfill,
)
from tldw_chatbook.Workspaces.models import DEFAULT_WORKSPACE_ID
from tldw_chatbook.Workspaces.registry_service import (
    DeferredWorkspaceToolProfileGuard,
    LocalWorkspaceRegistryService,
)


@contextmanager
def _bound_registry(root, permissions):
    db = WorkspaceDB(root / "ws.sqlite", client_id="workspace-test")
    try:
        registry = LocalWorkspaceRegistryService(db)
        guard = DeferredWorkspaceToolProfileGuard()
        registry.attach_tool_profile_guard(guard)
        registry.ensure_default_workspace()
        personas = LocalCharacterPersonaService(
            None, persona_store_path=root / "personas.json"
        )
        packs = ToolPackService.compose(
            permission_store=permissions,
            inventory=PermissionInventoryRegistry(current_permission_namespaces=set),
            workspace_registry=registry,
            receipt_root=root / "receipts",
        )
        guard.activate(packs.binding_guard)
        registry.set_agent_provisioner(
            WorkspaceAgentProvisioner(personas, permissions).provision
        )
        yield registry
    finally:
        db.close()


def test_workspace_creation_after_real_inherited_downgrade(tmp_path):
    local = LocalMCPControlService(
        store=LocalMCPStore(tmp_path / "local_mcp_store.json")
    )
    service = UnifiedMCPControlPlaneService(
        local_service=local, server_service=None, target_store=None, context_store=None
    )
    permissions = service.permission_store
    local.save_external_profile(
        LocalExternalMCPProfile(profile_id="demo", command="python")
    )

    def discover(description):
        tool = {
            "name": "search",
            "description": description,
            "inputSchema": {"type": "object"},
        }
        local.store.save_discovery_snapshot("demo", {"tools": [tool]})
        return local_tools_from_record(local.get_external_servers()[0])[0]

    with _bound_registry(tmp_path, permissions) as registry:
        first = registry.create_workspace(workspace_id="first", name="First")
        profile = first.assistant_defaults.tool_policy_profile_id
        key = "local:demo", "search"
        old = discover("Search docs")
        service.set_tool_state(*key, "allow", tool=old)
        assert (
            service.effective_tool_states([old], profile_id=profile)[key].state
            == "allow"
        )
        new = discover("Search current docs")
        changed = service.effective_tool_states([new], profile_id=profile)[key]
        assert changed.state == "ask" and changed.config_changed
        registry.create_workspace(workspace_id="second", name="Second")
        defaults = registry.get_workspace("second").assistant_defaults
        assert defaults is not None and defaults.tool_policy_profile_id == "ws-second"
        permissions.read_snapshot_strict()


def test_workspace_setup_runs_marker_repair_before_binding(tmp_path):
    store = MCPPermissionStore(tmp_path / "permissions.json")
    store.set_tool_state("local:demo", "search", "allow", definition_hash="a" * 64)
    payload = store.load()
    payload["profiles"]["ws-first"] = {
        "servers": {"local:demo": {"tools": {"search": {"config_changed": True}}}}
    }
    store.save(payload)
    reopened = MCPPermissionStore(store.path)
    with _bound_registry(tmp_path, reopened) as registry:
        registry.create_workspace(workspace_id="second", name="Second")
        defaults = registry.get_workspace("second").assistant_defaults
        assert defaults is not None and defaults.tool_policy_profile_id == "ws-second"
        reopened.read_snapshot_strict()
        assert reopened.get_tool_entry("local:demo", "search")["config_changed"] is True


def test_workspace_binding_diagnostic_identifies_invalid_shape_without_user_data(
    tmp_path,
):
    store = MCPPermissionStore(tmp_path / "permissions.json")
    payload = store.load()
    payload["profiles"]["private-name"] = {"servers": {}, "unknown": "secret-value"}
    store.save(payload)
    messages = []
    sink = logger.add(
        lambda message: messages.append(message.record["message"]), level="WARNING"
    )
    try:
        with _bound_registry(tmp_path, store) as registry:
            row = registry.create_workspace(workspace_id="second", name="Second")
            assert row.assistant_defaults is None
    finally:
        logger.remove(sink)
    assert any("bind.lifecycle_invalid" in m and "invalid_shape" in m for m in messages)
    assert all("private-name" not in m and "secret-value" not in m for m in messages)


class StubPersonaService:
    def __init__(self):
        self.created = []

    def create_persona_profile(self, payload):
        payload = dict(payload)
        payload.setdefault("id", f"local-persona-{len(self.created) + 1}")
        self.created.append(payload)
        return payload


def build(tmp_path: Path, personas=None):
    store = MCPPermissionStore(tmp_path / "mcp_permissions.json")
    provisioner = (
        WorkspaceAgentProvisioner(personas, store) if personas is not None else None
    )
    registry = LocalWorkspaceRegistryService(
        WorkspaceDB(tmp_path / "ws.sqlite", client_id="c1"),
        agent_provisioner=provisioner.provision if provisioner is not None else None,
    )
    return registry, store


def test_provision_creates_persona_profile_and_reference(tmp_path):
    personas = StubPersonaService()
    registry, store = build(tmp_path, personas)
    record = registry.create_workspace(workspace_id="w-2", name="Research")
    assert personas.created and personas.created[0]["name"] == "Research Agent"
    assert record.assistant_defaults is not None
    assert record.assistant_defaults.tool_policy_profile_id == "ws-w-2"
    assert "ws-w-2" in store.list_profiles()


def test_provision_failure_is_non_fatal(tmp_path):
    class Broken:
        def create_persona_profile(self, payload):
            raise RuntimeError("boom")

    registry, _store = build(tmp_path, Broken())
    record = registry.create_workspace(workspace_id="w-3", name="W3")
    assert record.assistant_defaults is None


def test_explicit_none_survives_creation_and_pending_backfill_restart(tmp_path):
    """A user opting out must never acquire an automatically created Persona."""
    personas = StubPersonaService()
    registry, store = build(tmp_path, personas)
    record = registry.create_workspace(
        workspace_id="plain", name="Plain", assistant_defaults=None
    )
    assert record.assistant_defaults is None
    assert personas.created == []
    registry.db.close()
    registry, store = build(tmp_path, personas)
    provisioner = WorkspaceAgentProvisioner(personas, store)
    assert run_workspace_agent_backfill(registry=registry, provisioner=provisioner) == 0
    assert registry.get_workspace("plain").assistant_defaults is None
    assert personas.created == []


def test_clear_survives_pending_backfill_restart(tmp_path):
    """Clearing a default is durable even before the global backfill completes."""
    personas = StubPersonaService()
    registry, store = build(tmp_path, personas)
    registry.create_workspace(workspace_id="clear", name="Clear")
    registry.clear_assistant_defaults("clear")
    registry.db.close()
    registry, store = build(tmp_path, personas)
    provisioner = WorkspaceAgentProvisioner(personas, store)
    assert run_workspace_agent_backfill(registry=registry, provisioner=provisioner) == 0
    assert registry.get_workspace("clear").assistant_defaults is None
    assert len(personas.created) == 1


def test_backfill_skips_archived_and_default_and_is_idempotent(tmp_path):
    registry, store = build(tmp_path)
    personas = StubPersonaService()
    provisioner = WorkspaceAgentProvisioner(personas, store)
    registry.ensure_default_workspace()
    registry.create_workspace(workspace_id="w-4", name="Keep")
    registry.create_workspace(workspace_id="w-5", name="Skip")
    registry.archive_workspace("w-5")
    first = run_workspace_agent_backfill(registry=registry, provisioner=provisioner)
    assert first == 1
    assert registry.get_workspace("w-4").assistant_defaults is not None
    assert registry.get_workspace("w-5").assistant_defaults is None
    assert run_workspace_agent_backfill(registry=registry, provisioner=provisioner) == 0


def test_backfill_retries_when_persist_fails(tmp_path):
    """A failed persist must not mark the backfill complete (Qodo #1).

    Transient persistence failures previously still set the completion
    flag, permanently leaving that workspace without defaults. The flag
    must stay unset so the next startup retries; the retry (with the
    stub fixed) then completes.
    """
    from tldw_chatbook.Workspaces.registry_service import (
        WorkspaceRegistryServiceError,
    )

    class FlakyPersistRegistry(LocalWorkspaceRegistryService):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.fail_next = False

        def set_assistant_defaults(self, *args, **kwargs):
            if self.fail_next:
                self.fail_next = False
                raise WorkspaceRegistryServiceError("persist boom")
            return super().set_assistant_defaults(*args, **kwargs)

    personas = StubPersonaService()
    store = MCPPermissionStore(tmp_path / "mcp_permissions.json")
    provisioner = WorkspaceAgentProvisioner(personas, store)
    registry = FlakyPersistRegistry(
        WorkspaceDB(tmp_path / "ws.sqlite", client_id="c1"),
    )
    registry.create_workspace(workspace_id="w-8", name="Retry Me")

    registry.fail_next = True
    assert run_workspace_agent_backfill(registry=registry, provisioner=provisioner) == 0
    assert registry.db.is_agent_backfill_complete() is False

    second = run_workspace_agent_backfill(registry=registry, provisioner=provisioner)
    assert second == 1
    assert registry.get_workspace("w-8").assistant_defaults is not None
    assert registry.db.is_agent_backfill_complete() is True


def test_default_workspace_is_not_provisioned(tmp_path):
    """The ctor hook must not seed an agent onto the built-in Default workspace.

    ``ensure_default_workspace`` reaches ``create_workspace`` for the Default
    workspace whenever its row is missing, and the backfill deliberately skips
    Default -- the create-time hook must agree (task-8).
    """
    personas = StubPersonaService()
    registry, store = build(tmp_path, personas)
    registry.ensure_default_workspace()
    default_record = registry.get_workspace(DEFAULT_WORKSPACE_ID)
    assert default_record is not None
    assert default_record.assistant_defaults is None
    assert personas.created == []


def test_set_agent_provisioner_wires_post_construction(tmp_path):
    """app.py wires the registry before persona services exist (task-8).

    The hook therefore has to be attachable after construction; creations
    after the attach point are provisioned, before are not.
    """
    personas = StubPersonaService()
    registry, store = build(tmp_path)
    registry.create_workspace(workspace_id="w-6", name="Before Wire")
    provisioner = WorkspaceAgentProvisioner(personas, store)
    registry.set_agent_provisioner(provisioner.provision)
    wired = registry.create_workspace(workspace_id="w-7", name="After Wire")
    assert wired.assistant_defaults is not None
    assert wired.assistant_defaults.tool_policy_profile_id == "ws-w-7"
    assert [payload["name"] for payload in personas.created] == ["After Wire Agent"]


def test_create_time_provisioning_and_backfill_traverse_tool_profile_guard(tmp_path):
    """Provisioning helpers must persist only through the guarded registry writer."""

    class RecordingGuard:
        def __init__(self):
            self.calls = []

        @contextmanager
        def mutation_scope(self, **kwargs):
            self.calls.append(kwargs)
            yield

    personas = StubPersonaService()
    registry, store = build(tmp_path)
    guard = RecordingGuard()
    registry.attach_tool_profile_guard(guard)
    provisioner = WorkspaceAgentProvisioner(personas, store)
    registry.set_agent_provisioner(provisioner.provision)

    created = registry.create_workspace(workspace_id="w-live", name="Live")
    assert created.assistant_defaults is not None
    assert [call["action"] for call in guard.calls] == ["create", "set"]
    assert guard.calls[0]["intended_defaults"] is None
    assert guard.calls[1]["intended_defaults"].tool_policy_profile_id == "ws-w-live"

    registry.set_agent_provisioner(None)
    registry.create_workspace(workspace_id="w-backfill", name="Backfill")
    guard.calls.clear()
    assert run_workspace_agent_backfill(registry=registry, provisioner=provisioner) == 1
    assert [call["action"] for call in guard.calls] == ["set"]
    assert guard.calls[0]["intended_defaults"].tool_policy_profile_id == "ws-w-backfill"
