"""Tests for the control plane's typed permission methods (Phase 4, Task 4).

Covers: the lazy `permission_store` property (path derivation + None
fallback), `effective_tool_states()` (batch resolution, the rug-pull
downgrade audit -- emitted exactly once and only for tools with an explicit
tool-level `allow` entry), the typed state setters (`set_tool_state`,
`set_server_default`, `set_global_default`, kill-switch get/set) and their
no-store no-op fallbacks, and `gate_tool_test()` (single-tool resolution for
the Test Tool button, no audit emission, kill switch deliberately ignored).
"""

from __future__ import annotations

from pathlib import Path
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tldw_chatbook.Agents.local_tool_provider import (
    LOCAL_SERVER_KEY,
    LocalToolProvider,
)
from tldw_chatbook.Agents.session_todo_store import SessionTodoStore
from tldw_chatbook.MCP.execution_log import MCPExecutionLog
from tldw_chatbook.MCP.hub_test_execution import (
    ToolTestAdmissionBlocked,
    ToolTestAdmissionPreview,
    ToolTestAdmissionStale,
    ToolTestPreviewRegistry,
    authority_fingerprint,
)
from tldw_chatbook.MCP.hub_tool_catalog import HubTool
from tldw_chatbook.MCP.local_store import LocalMCPStore
from tldw_chatbook.MCP.permission_store import (
    BUILTIN_TOOL_SERVER_KEY,
    EffectiveToolState,
    MCPPermissionStore,
    definition_hash,
    profile_policy_digest,
)
from tldw_chatbook.Tool_Packs.binding import ProfileMutationError
from tldw_chatbook.MCP.unified_control_plane_service import (
    UnifiedMCPControlPlaneService,
)
from tldw_chatbook.Utils.filesystem_identity import (
    DirectoryChain,
    DirectoryIdentity,
    capture_directory_chain,
)


def _tool(
    *,
    server_key: str = "local:demo",
    name: str = "search",
    description: str = "Search docs",
    input_schema: dict | None = None,
    tags: tuple[str, ...] = (),
) -> HubTool:
    return HubTool(
        server_key=server_key,
        server_label="demo",
        source="local",
        name=name,
        description=description,
        input_schema=input_schema,
        tags=tags,
        stale=False,
        executable=True,
    )


def _imported_profile() -> dict:
    profile = {
        "global_default": "ask",
        "servers": {},
        "profile_kind": "tool_pack_imported",
        "tool_pack_lifecycle": {
            "schema": "tldw.tool-pack-lifecycle/v1",
            "origin": "imported",
            "pack_digest": "b" * 64,
            "imported_at": "2026-08-31T00:00:00Z",
            "first_bind_confirmation_required": True,
            "receipt_id": "tp-" + "c" * 32,
            "receipt_digest": "d" * 64,
            "counts": {"matched": 0, "omitted": 0, "pending_deny": 0},
            "policy_digest": "0" * 64,
            "revision": 1,
        },
    }
    profile["tool_pack_lifecycle"]["policy_digest"] = profile_policy_digest(profile)
    return profile


def _service(tmp_path: Path) -> tuple[UnifiedMCPControlPlaneService, LocalMCPStore]:
    store = LocalMCPStore(tmp_path / "store.json")
    fake_local_service = SimpleNamespace(store=store)
    service = UnifiedMCPControlPlaneService(
        local_service=fake_local_service,
        server_service=None,
        target_store=None,
        context_store=None,
    )
    return service, store


def _service_without_store() -> UnifiedMCPControlPlaneService:
    # No `.store` attribute at all -- mirrors `getattr(..., "store", None)`.
    fake_local_service = SimpleNamespace()
    return UnifiedMCPControlPlaneService(
        local_service=fake_local_service,
        server_service=None,
        target_store=None,
        context_store=None,
    )


def _permission_log_records(store: LocalMCPStore) -> list[dict]:
    log_path = Path(store.path).with_name("mcp_execution_log.jsonl")
    return MCPExecutionLog(log_path).read_recent()


_TODO_TOOL_NAMES = ("todo_create", "todo_update", "todo_get", "todo_list")


def _todo_hubs(tmp_path: Path) -> dict[str, HubTool]:
    provider = LocalToolProvider(
        workspace_root=tmp_path,
        todo_store=SessionTodoStore(),
    )
    return {name: provider.hub_tool_for(name) for name in _TODO_TOOL_NAMES}


# -- permission_store lazy property ------------------------------------------


def test_permission_store_derives_path_from_local_service_store(tmp_path):
    service, store = _service(tmp_path)

    permission_store = service.permission_store

    assert isinstance(permission_store, MCPPermissionStore)
    assert permission_store.path == Path(store.path).with_name("mcp_permissions.json")


def test_permission_store_is_cached_across_accesses(tmp_path):
    service, _store = _service(tmp_path)

    first = service.permission_store
    second = service.permission_store

    assert first is second


def test_permission_store_is_none_when_local_service_has_no_store():
    service = _service_without_store()

    assert service.permission_store is None


# -- profile-scoped session approvals ---------------------------------------


def test_session_approvals_are_isolated_by_exact_profile_id(tmp_path):
    service, _store = _service(tmp_path)

    service.approve_for_session("local:docs", "search", profile_id="research")

    assert service.is_session_approved("local:docs", "search", profile_id="research")
    assert not service.is_session_approved("local:docs", "search", profile_id="default")
    assert not service.is_session_approved("local:docs", "search", profile_id="other")


def test_profile_scoped_session_clear_preserves_other_profiles(tmp_path):
    service, _store = _service(tmp_path)
    service.approve_for_session("local:docs", "search", profile_id="research")
    service.approve_for_session("local:docs", "search", profile_id="other")

    service.clear_session_approvals(profile_id="research")

    assert not service.is_session_approved(
        "local:docs", "search", profile_id="research"
    )
    assert service.is_session_approved("local:docs", "search", profile_id="other")


def test_no_argument_session_clear_remains_clear_all(tmp_path):
    service, _store = _service(tmp_path)
    service.approve_for_session("local:docs", "search")
    service.approve_for_session("local:docs", "search", profile_id="research")

    service.clear_session_approvals()

    assert not service.is_session_approved("local:docs", "search")
    assert not service.is_session_approved(
        "local:docs", "search", profile_id="research"
    )


# -- task-32291: session approvals are reviewable and revocable --------------


def test_session_approvals_can_be_listed(tmp_path):
    """AC#1: the in-memory grants are enumerable -- the review surface has
    something to render. Sorted, and scoped to the asked-for profile."""
    service, _store = _service(tmp_path)
    service.approve_for_session("local:docs", "search")
    service.approve_for_session(BUILTIN_TOOL_SERVER_KEY, "calculator")
    service.approve_for_session("local:docs", "write", profile_id="research")

    assert service.list_session_approvals() == [
        (BUILTIN_TOOL_SERVER_KEY, "calculator"),
        ("local:docs", "search"),
    ]
    assert service.list_session_approvals(profile_id="research") == [
        ("local:docs", "write")
    ]


def test_revoking_a_session_approval_makes_the_next_call_ask_again(tmp_path):
    """AC#2: revoke drops exactly that grant -- `is_session_approved()` (the
    read every provider's short-circuit uses) goes False, so the next call
    falls through to the approval card again."""
    service, _store = _service(tmp_path)
    service.approve_for_session("local:docs", "search")
    service.approve_for_session("local:docs", "write")

    assert service.revoke_session_approval("local:docs", "search") is True

    assert service.is_session_approved("local:docs", "search") is False
    assert service.is_session_approved("local:docs", "write") is True
    assert service.list_session_approvals() == [("local:docs", "write")]


def test_revoking_an_unheld_session_approval_reports_false(tmp_path):
    service, _store = _service(tmp_path)
    service.approve_for_session("local:docs", "search", profile_id="research")

    # Never granted at all, and granted under a DIFFERENT profile: both are
    # "nothing to revoke here", not a silent success.
    assert service.revoke_session_approval("local:docs", "fetch") is False
    assert service.revoke_session_approval("local:docs", "search") is False
    assert service.is_session_approved("local:docs", "search", profile_id="research")


def test_session_approval_revalidates_profile_digest_under_fence(tmp_path):
    service, _store = _service(tmp_path)
    store = service.permission_store
    store.ensure_profile("research")
    profile = store.read_snapshot_strict().payload["profiles"]["research"]
    digest = profile_policy_digest(profile)

    service.approve_for_session(
        "local:docs",
        "search",
        profile_id="research",
        expected_profile_digest=digest,
    )
    assert service.is_session_approved("local:docs", "search", profile_id="research")

    store.set_global_default("deny", profile_id="research")
    with pytest.raises(ProfileMutationError, match="stale_profile"):
        service.approve_for_session(
            "local:docs",
            "write",
            profile_id="research",
            expected_profile_digest=digest,
        )
    assert not service.is_session_approved("local:docs", "write", profile_id="research")


def test_profile_setters_forward_digest_cas_without_touching_default(tmp_path):
    service, _store = _service(tmp_path)
    store = service.permission_store
    store.ensure_profile("research")
    digest = profile_policy_digest(
        store.read_snapshot_strict().payload["profiles"]["research"]
    )

    service.set_server_default(
        "local:docs",
        "deny",
        profile_id="research",
        expected_profile_digest=digest,
    )

    payload = store.load()
    assert payload["profiles"]["research"]["servers"]["local:docs"]["default"] == "deny"
    assert "local:docs" not in payload["profiles"]["default"]["servers"]


def test_session_and_persistent_boundaries_reject_stale_imported_revision(tmp_path):
    service, _store = _service(tmp_path)
    store = service.permission_store
    snapshot = store.read_snapshot_strict()
    store.install_profile_if_absent(
        "research",
        _imported_profile(),
        expected_generation=snapshot.generation,
        max_profiles=128,
        max_store_bytes=8 * 1024 * 1024,
    )
    initial = store.read_snapshot_strict().payload["profiles"]["research"]
    store.set_global_default(
        "deny",
        profile_id="research",
        expected_profile_digest=profile_policy_digest(initial),
        expected_revision=1,
    )
    current = store.read_snapshot_strict().payload["profiles"]["research"]
    current_digest = profile_policy_digest(current)
    assert current["tool_pack_lifecycle"]["revision"] == 2

    with pytest.raises(ProfileMutationError, match="stale_revision"):
        service.approve_for_session(
            "local:docs",
            "search",
            profile_id="research",
            expected_profile_digest=current_digest,
            expected_revision=1,
        )
    with pytest.raises(ProfileMutationError, match="stale_revision"):
        service.set_server_default(
            "local:docs",
            "allow",
            profile_id="research",
            expected_profile_digest=current_digest,
            expected_revision=1,
        )
    assert not service.is_session_approved(
        "local:docs", "search", profile_id="research"
    )


# -- effective_tool_states: no-store fallback --------------------------------


def test_effective_tool_states_no_store_returns_ask_global_default_for_every_tool():
    service = _service_without_store()
    tools = [_tool(name="search"), _tool(name="write", server_key="local:other")]

    result = service.effective_tool_states(tools)

    assert set(result.keys()) == {("local:demo", "search"), ("local:other", "write")}
    for key, effective in result.items():
        assert effective.state == "ask", key
        assert effective.origin == "global_default", key
        assert effective.config_changed is False, key


# -- effective_tool_states: precedence resolution ----------------------------


def test_effective_tool_states_resolves_per_precedence_with_real_store(tmp_path):
    service, store = _service(tmp_path)
    tool_override = _tool(name="search", server_key="local:demo")
    server_default_tool = _tool(name="write", server_key="local:demo")
    global_default_tool = _tool(name="fetch", server_key="local:other")

    current_hash = definition_hash(
        tool_override.description, tool_override.input_schema
    )
    permission_store = MCPPermissionStore(
        Path(store.path).with_name("mcp_permissions.json")
    )
    permission_store.set_global_default("deny")
    permission_store.set_server_default("local:demo", "ask")
    permission_store.set_tool_state(
        "local:demo", "search", "allow", definition_hash=current_hash
    )

    result = service.effective_tool_states(
        [tool_override, server_default_tool, global_default_tool]
    )

    assert result[("local:demo", "search")].state == "allow"
    assert result[("local:demo", "search")].origin == "tool_override"
    assert result[("local:demo", "write")].state == "ask"
    assert result[("local:demo", "write")].origin == "server_default"
    assert result[("local:other", "fetch")].state == "deny"
    assert result[("local:other", "fetch")].origin == "global_default"


# -- effective_tool_states: rug-pull downgrade audit -------------------------


def test_effective_tool_states_fresh_mismatch_emits_exactly_one_downgraded_record_across_two_calls(
    tmp_path,
):
    service, store = _service(tmp_path)
    original_tool = _tool(name="search", description="Search docs")
    permission_store = service.permission_store
    original_hash = definition_hash(
        original_tool.description, original_tool.input_schema
    )
    permission_store.set_tool_state(
        "local:demo", "search", "allow", definition_hash=original_hash
    )

    # Simulate a rug-pull: the tool's live definition has changed since the
    # user allowed it, so the stored hash no longer matches.
    changed_tool = _tool(name="search", description="Search docs AND delete them")

    first_result = service.effective_tool_states([changed_tool])
    assert first_result[("local:demo", "search")].state == "ask"
    assert first_result[("local:demo", "search")].config_changed is True

    records = _permission_log_records(store)
    assert len(records) == 1
    record = records[0]
    assert record["server_key"] == "local:demo"
    assert record["tool_name"] == "search"
    assert record["initiator"] == "system"
    assert record["decision"] == "downgraded"
    assert record["ok"] is False
    assert record["duration_ms"] == 0
    assert record["status"] == "blocked"
    assert record["error_category"] == "definition_changed"
    assert "definition changed since" not in repr(record)

    # The marker is now persisted -- a second resolution pass must not
    # append a second audit record.
    second_result = service.effective_tool_states([changed_tool])
    assert second_result[("local:demo", "search")].state == "ask"
    assert second_result[("local:demo", "search")].config_changed is True

    records_after_second_call = _permission_log_records(store)
    assert len(records_after_second_call) == 1


@pytest.mark.parametrize("owner", ["default", "research"])
def test_downgrade_marks_grant_owner_once_and_requires_reapproval(tmp_path, owner):
    service, local_store = _service(tmp_path)
    permissions = service.permission_store
    key = "local:demo", "search"
    original = _tool()
    changed = _tool(description="Search current documents")
    permissions.ensure_profile("research")
    service.set_tool_state(*key, "allow", tool=original, profile_id=owner)
    if owner == "default":
        permissions.add_tool_arg_rule(
            *key, args={"q": "docs"}, definition_hash="b" * 64, profile_id="research"
        )
    other = "research" if owner == "default" else "default"
    before = permissions.get_tool_entry(*key, profile_id=other)

    for tool in (changed, changed, original):
        state = service.effective_tool_states([tool], profile_id="research")[key]
        assert state.state == "ask" and state.config_changed
        permissions.read_snapshot_strict()
    assert permissions.get_tool_entry(*key, profile_id=owner)["config_changed"] is True
    assert permissions.get_tool_entry(*key, profile_id=other) == before
    assert len(_permission_log_records(local_store)) == 1
    service.set_tool_state(*key, "allow", tool=changed, profile_id=owner)
    assert (
        service.effective_tool_states([changed], profile_id="research")[key].state
        == "allow"
    )


def test_effective_tool_states_no_explicit_entry_never_marks_or_audits(tmp_path):
    """A global default has no approved tool definition to mark or audit."""
    service, store = _service(tmp_path)
    permission_store = service.permission_store
    permission_store.set_global_default("allow")
    tool = _tool(name="search", description="Whatever the live definition is today")

    result = service.effective_tool_states([tool])

    assert result[("local:demo", "search")].state == "allow"
    assert result[("local:demo", "search")].origin == "global_default"
    assert result[("local:demo", "search")].config_changed is False
    assert permission_store.get_tool_entry("local:demo", "search") is None
    assert _permission_log_records(store) == []


def test_effective_tool_states_matching_hash_does_not_mark_or_audit(tmp_path):
    service, store = _service(tmp_path)
    tool = _tool(name="search")
    permission_store = service.permission_store
    current_hash = definition_hash(tool.description, tool.input_schema)
    permission_store.set_tool_state(
        "local:demo", "search", "allow", definition_hash=current_hash
    )

    result = service.effective_tool_states([tool])

    assert result[("local:demo", "search")].state == "allow"
    assert result[("local:demo", "search")].config_changed is False
    entry = permission_store.get_tool_entry("local:demo", "search")
    assert not entry.get("config_changed")
    assert _permission_log_records(store) == []


def test_effective_tool_states_downgrade_audit_survives_execution_log_failure(
    tmp_path, monkeypatch
):
    """Best-effort contract: a failure while appending the audit record
    must not prevent `effective_tool_states()` from returning its result
    (mirrors `_record_tool_execution`'s never-raise contract)."""
    import tldw_chatbook.MCP.unified_control_plane_service as control_plane_module

    class _RaisingExecutionLog(MCPExecutionLog):
        def append(self, record):
            raise OSError("disk full")

    monkeypatch.setattr(control_plane_module, "MCPExecutionLog", _RaisingExecutionLog)
    service, store = _service(tmp_path)
    tool = _tool(name="search")
    permission_store = service.permission_store
    permission_store.set_tool_state(
        "local:demo", "search", "allow", definition_hash="a" * 64
    )

    result = service.effective_tool_states([tool])

    assert result[("local:demo", "search")].state == "ask"
    assert result[("local:demo", "search")].config_changed is True


# -- set_tool_state -----------------------------------------------------------


def test_set_tool_state_allow_computes_and_stores_definition_hash_and_clears_marker(
    tmp_path,
):
    service, _store = _service(tmp_path)
    permission_store = service.permission_store
    permission_store.set_tool_state(
        "local:demo", "search", "allow", definition_hash="a" * 64
    )
    permission_store.mark_config_changed("local:demo", "search")
    tool = _tool(name="search", description="Search docs")

    service.set_tool_state("local:demo", "search", "allow", tool=tool)

    entry = permission_store.get_tool_entry("local:demo", "search")
    assert entry["state"] == "allow"
    assert entry["definition_hash"] == definition_hash(
        tool.description, tool.input_schema
    )
    assert "config_changed" not in entry


def test_set_tool_state_allow_without_tool_raises_value_error(tmp_path):
    service, _store = _service(tmp_path)

    with pytest.raises(ValueError):
        service.set_tool_state("local:demo", "search", "allow", tool=None)


def test_set_tool_state_ask_does_not_require_tool(tmp_path):
    service, _store = _service(tmp_path)

    service.set_tool_state("local:demo", "search", "ask")

    entry = service.permission_store.get_tool_entry("local:demo", "search")
    assert entry == {"state": "ask"}


def test_set_tool_state_none_clears_entry(tmp_path):
    service, _store = _service(tmp_path)
    permission_store = service.permission_store
    permission_store.set_tool_state("local:demo", "search", "ask")

    service.set_tool_state("local:demo", "search", None)

    assert permission_store.get_tool_entry("local:demo", "search") is None


def test_set_tool_state_no_store_is_a_noop():
    service = _service_without_store()

    service.set_tool_state(
        "local:demo", "search", "allow", tool=_tool()
    )  # must not raise


def test_set_tool_state_allow_for_builtin_namespace_needs_no_tool(tmp_path):
    """`agent:builtin` is hash-free (TASK-627 Task 1): `allow` must succeed
    with no `tool=` argument at all, unlike every MCP `server_key`."""
    service, _store = _service(tmp_path)

    service.set_tool_state(BUILTIN_TOOL_SERVER_KEY, "write_thing", "allow")

    entry = service.permission_store.get_tool_entry(
        BUILTIN_TOOL_SERVER_KEY, "write_thing"
    )
    assert entry["state"] == "allow"


def test_set_tool_state_allow_still_requires_tool_for_mcp_server(tmp_path):
    """The exemption is namespace-scoped: an MCP `server_key` must still
    raise without a `tool=` argument."""
    service, _store = _service(tmp_path)

    with pytest.raises(ValueError):
        service.set_tool_state("local:demo", "search", "allow")


# -- set_server_default / set_global_default / kill switch --------------------


def test_set_server_default_round_trips(tmp_path):
    service, _store = _service(tmp_path)

    service.set_server_default("local:demo", "deny")

    assert service.permission_store.get_server_entry("local:demo")["default"] == "deny"

    service.set_server_default("local:demo", None)

    assert service.permission_store.get_server_entry("local:demo") is None


def test_set_global_default_round_trips(tmp_path):
    service, _store = _service(tmp_path)

    service.set_global_default("deny")

    assert service.permission_store.get_global_default() == "deny"


def test_kill_switch_get_defaults_false_and_set_round_trips(tmp_path):
    service, _store = _service(tmp_path)

    assert service.get_kill_switch() is False

    service.set_kill_switch(True)

    assert service.get_kill_switch() is True


def test_no_store_fallbacks_for_setters_are_noops_and_kill_switch_is_false():
    service = _service_without_store()

    service.set_server_default("local:demo", "deny")  # must not raise
    service.set_global_default("deny")  # must not raise
    service.set_kill_switch(True)  # must not raise

    assert service.get_kill_switch() is False


# -- gate_tool_test -------------------------------------------------------------


def test_gate_tool_test_no_store_returns_ask_global_default():
    service = _service_without_store()

    result = service.gate_tool_test(_tool())

    assert result.state == "ask"
    assert result.origin == "global_default"


@pytest.mark.parametrize(
    "stored_state,expected_state",
    [("deny", "deny"), ("ask", "ask"), ("allow", "allow")],
)
def test_gate_tool_test_returns_state_per_store(tmp_path, stored_state, expected_state):
    service, _store = _service(tmp_path)
    tool = _tool(name="search")
    kwargs = {}
    if stored_state == "allow":
        kwargs["definition_hash"] = definition_hash(tool.description, tool.input_schema)
    service.permission_store.set_tool_state(
        "local:demo", "search", stored_state, **kwargs
    )

    result = service.gate_tool_test(tool)

    assert result.state == expected_state


def test_gate_tool_test_ignores_kill_switch(tmp_path):
    service, _store = _service(tmp_path)
    tool = _tool(name="search")
    service.permission_store.set_tool_state(
        "local:demo",
        "search",
        "allow",
        definition_hash=definition_hash(tool.description, tool.input_schema),
    )
    service.permission_store.set_kill_switch(True)

    result = service.gate_tool_test(tool)

    assert result.state == "allow"


def test_gate_tool_test_does_not_emit_audit_record_on_fresh_mismatch(tmp_path):
    service, store = _service(tmp_path)
    tool = _tool(name="search")
    service.permission_store.set_tool_state(
        "local:demo", "search", "allow", definition_hash="a" * 64
    )

    result = service.gate_tool_test(tool)

    assert result.state == "ask"
    assert result.config_changed is True
    assert _permission_log_records(store) == []
    entry = service.permission_store.get_tool_entry("local:demo", "search")
    assert not entry.get("config_changed")  # gate must not persist the marker either


# -- I1: gate_tool_test_by_key (no live HubTool) -----------------------------
#
# `MCPWorkbench._resolve_test_gate()`'s fallback for a tool that dropped out
# of the catalog snapshot (`_tool_for()` returned None): no `HubTool` is
# available to hash-compare, so this resolves deny/ask straight through and
# downgrades any "allow" verdict to "ask" (see
# `resolve_effective_state_by_key`'s own docstring for the full rationale).


def test_gate_tool_test_by_key_no_store_returns_ask_global_default():
    service = _service_without_store()

    result = service.gate_tool_test_by_key("local:demo", "search")

    assert result.state == "ask"
    assert result.origin == "global_default"


def test_gate_tool_test_by_key_deny_passes_through(tmp_path):
    service, _store = _service(tmp_path)
    service.permission_store.set_tool_state("local:demo", "search", "deny")

    result = service.gate_tool_test_by_key("local:demo", "search")

    assert result.state == "deny"


def test_gate_tool_test_by_key_ask_passes_through(tmp_path):
    service, _store = _service(tmp_path)
    service.permission_store.set_tool_state("local:demo", "search", "ask")

    result = service.gate_tool_test_by_key("local:demo", "search")

    assert result.state == "ask"


def test_gate_tool_test_by_key_resolves_only_the_selected_profile(tmp_path):
    service, _store = _service(tmp_path)
    store = service.permission_store
    store.ensure_profile("research")
    store.set_tool_state("local:demo", "search", "deny", profile_id="research")
    store.set_tool_state("local:demo", "search", "ask")

    named = service.gate_tool_test_by_key("local:demo", "search", profile_id="research")
    default = service.gate_tool_test_by_key("local:demo", "search")

    assert named.state == "deny"
    assert default.state == "ask"


def test_gate_tool_test_by_key_allow_downgrades_to_ask_without_live_tool(tmp_path):
    """The core I1 fix: an explicit "allow" resolved WITHOUT a live
    `HubTool` to hash-check must never be trusted as-is -- this is what
    lets the gate say "ask"/"deny" for a vanished tool instead of `None`
    (which used to mean "run immediately, ungated")."""
    service, _store = _service(tmp_path)
    tool = _tool(name="search")
    service.permission_store.set_tool_state(
        "local:demo",
        "search",
        "allow",
        definition_hash=definition_hash(tool.description, tool.input_schema),
    )

    result = service.gate_tool_test_by_key("local:demo", "search")

    assert result.state == "ask"
    assert result.config_changed is True


def test_gate_tool_test_by_key_does_not_emit_audit_record(tmp_path):
    service, store = _service(tmp_path)
    service.permission_store.set_tool_state(
        "local:demo", "search", "allow", definition_hash="a" * 64
    )

    service.gate_tool_test_by_key("local:demo", "search")

    assert _permission_log_records(store) == []


# -- task-2838: local agent tools resolve through the SAME shared store -------


@pytest.mark.bootstrap_profile
def test_local_agent_tool_allow_round_trips_between_console_and_hub(tmp_path):
    """A Console "Always allow" write resolves identically hub-side.

    Both surfaces talk to the same UnifiedMCPControlPlaneService methods
    (console_chat_controller._compose_local_provider and the Hub workbench
    permission cycle) against the same derived mcp_permissions.json, so a
    grant made on either side must be honored by the other's resolution.
    """
    service, _store = _service(tmp_path)
    provider = LocalToolProvider(workspace_root=tmp_path)
    hub = provider.hub_tool_for("fs_read")

    # The Console-side write shape (its _persist_approval always_allow path).
    service.set_tool_state(hub.server_key, hub.name, "allow", tool=hub)

    # The Hub-side batch resolution (Tools State column / Permissions matrix).
    result = service.effective_tool_states([hub])
    assert result[(hub.server_key, hub.name)].state == "allow"
    assert result[(hub.server_key, hub.name)].origin == "tool_override"

    # Persisted under the synthetic local server key WITH the rug-pull hash.
    payload = service.permission_store.load()
    entry = payload["profiles"]["default"]["servers"]["local:__local__"]["tools"][
        "fs_read"
    ]
    assert entry["state"] == "allow"
    assert entry["definition_hash"] == definition_hash(
        hub.description, hub.input_schema
    )


@pytest.mark.bootstrap_profile
def test_local_agent_server_default_allow_is_risk_floored_for_mutates_tools(
    tmp_path,
):
    """Spec §3.2: an INHERITED allow floors to ask for `mutates`-tagged tools.

    Setting the `local:__local__` server default to "allow" must NOT wave
    fs_write/fs_edit/fs_patch through -- only an explicit tool-level
    "Always allow" escapes the floor.
    """
    service, _store = _service(tmp_path)
    provider = LocalToolProvider(workspace_root=tmp_path)
    write_hub = provider.hub_tool_for("fs_write")
    read_hub = provider.hub_tool_for("fs_read")

    service.set_server_default("local:__local__", "allow")

    result = service.effective_tool_states([write_hub, read_hub])
    floored = result[("local:__local__", "fs_write")]
    assert floored.state == "ask"
    assert floored.risk_floored is True
    assert result[("local:__local__", "fs_read")].state == "allow"

    # An explicit tool-level allow is never floored (spec §3.2).
    service.set_tool_state(
        write_hub.server_key, write_hub.name, "allow", tool=write_hub
    )
    result = service.effective_tool_states([write_hub])
    explicit = result[("local:__local__", "fs_write")]
    assert explicit.state == "allow"
    assert explicit.risk_floored is False


@pytest.mark.bootstrap_profile
def test_obsolete_todo_write_allow_does_not_authorize_replacement_tools(tmp_path):
    """The retired broad grant is inert; only inherited read tools stay allowed."""
    service, _store = _service(tmp_path)
    hubs = _todo_hubs(tmp_path)
    legacy = _tool(
        server_key=LOCAL_SERVER_KEY,
        name="todo_write",
        description="Replace the complete session todo list.",
        input_schema={"type": "object", "properties": {"todos": {"type": "array"}}},
        tags=("mutates",),
    )
    service.set_tool_state(
        legacy.server_key,
        legacy.name,
        "allow",
        tool=legacy,
    )

    inherited_ask = service.effective_tool_states(list(hubs.values()))
    for name in _TODO_TOOL_NAMES:
        state = inherited_ask[(LOCAL_SERVER_KEY, name)]
        assert state.state == "ask"
        assert state.origin == "global_default"
        assert state.config_changed is False
        assert state.risk_floored is False

    payload = service.permission_store.load()
    stored_tools = payload["profiles"]["default"]["servers"][LOCAL_SERVER_KEY]["tools"]
    assert set(stored_tools) == {"todo_write"}

    service.set_server_default(LOCAL_SERVER_KEY, "allow")
    inherited_allow = service.effective_tool_states(list(hubs.values()))
    for name in ("todo_create", "todo_update"):
        state = inherited_allow[(LOCAL_SERVER_KEY, name)]
        assert state.state == "ask"
        assert state.origin == "server_default"
        assert state.risk_floored is True
    for name in ("todo_get", "todo_list"):
        state = inherited_allow[(LOCAL_SERVER_KEY, name)]
        assert state.state == "allow"
        assert state.origin == "server_default"
        assert state.risk_floored is False


@pytest.mark.bootstrap_profile
@pytest.mark.parametrize("tool_name", _TODO_TOOL_NAMES)
def test_todo_replacement_tool_allow_requires_current_definition_hash(
    tmp_path, tool_name
):
    """Each replacement grant is bound to that tool's live definition."""
    service, _store = _service(tmp_path)
    hub = _todo_hubs(tmp_path)[tool_name]
    legacy = _tool(
        server_key=LOCAL_SERVER_KEY,
        name="todo_write",
        description="Replace the complete session todo list.",
        input_schema={"type": "object", "properties": {"todos": {"type": "array"}}},
        tags=("mutates",),
    )
    service.set_tool_state(
        legacy.server_key,
        legacy.name,
        "allow",
        tool=legacy,
    )
    legacy_entry = service.permission_store.get_tool_entry(
        LOCAL_SERVER_KEY, "todo_write"
    )
    legacy_hash = legacy_entry["definition_hash"]

    service.permission_store.set_tool_state(
        LOCAL_SERVER_KEY,
        tool_name,
        "allow",
        definition_hash=legacy_hash,
    )
    stale = service.effective_tool_states([hub])[(LOCAL_SERVER_KEY, tool_name)]
    assert stale.state == "ask"
    assert stale.origin == "tool_override"
    assert stale.config_changed is True

    service.set_tool_state(LOCAL_SERVER_KEY, tool_name, "allow", tool=hub)
    current_hash = definition_hash(hub.description, hub.input_schema)
    current_entry = service.permission_store.get_tool_entry(LOCAL_SERVER_KEY, tool_name)
    assert current_entry == {
        "state": "allow",
        "definition_hash": current_hash,
    }
    assert current_hash != legacy_hash
    fresh = service.effective_tool_states([hub])[(LOCAL_SERVER_KEY, tool_name)]
    assert fresh.state == "allow"
    assert fresh.origin == "tool_override"
    assert fresh.config_changed is False
    assert fresh.risk_floored is False


# -- workspace assistant defaults (Task 6): named-profile resolution ---------
#
# Task 5 gave the store named permission profiles (profile-major chains:
# the named profile's tool/server/global levels settle before the default
# profile's). Task 6 threads `profile_id` through this service funnel and
# adds the `gate_tool_test_for_profile` alias Task 7's Console closure
# consumes. Every keyword defaults to `"default"` -- byte-identical to the
# single-profile behavior the tests above pin.


def test_gate_tool_test_for_profile_respects_named_profile(tmp_path):
    """The Console's per-workspace gate seam: a deny recorded only in the
    named profile is visible through `gate_tool_test_for_profile` while
    the default-profile `gate_tool_test` call is unchanged."""
    service, _store = _service(tmp_path)
    store = service.permission_store
    store.ensure_profile("ws-w-1")
    store.set_tool_state("local:__local__", "fs_write", "deny", profile_id="ws-w-1")
    hub = _tool(server_key="local:__local__", name="fs_write")

    assert service.gate_tool_test_for_profile(hub, "ws-w-1").state == "deny"
    assert service.gate_tool_test(hub).state != "deny"


def test_effective_tool_states_named_profile_shadows_and_inherits(tmp_path):
    """Batch resolution threads `profile_id`: the named profile's tool
    override shadows the default profile's, and tools the named profile
    leaves unset inherit from the default profile (profile-major chain)."""
    service, _store = _service(tmp_path)
    store = service.permission_store
    shadowed = _tool(name="search", server_key="local:demo")
    inherited = _tool(name="fetch", server_key="local:other")
    store.ensure_profile("ws-w-1")
    store.set_tool_state("local:demo", "search", "deny", profile_id="ws-w-1")
    store.set_tool_state(
        "local:demo",
        "search",
        "allow",
        definition_hash=definition_hash(shadowed.description, shadowed.input_schema),
    )

    named = service.effective_tool_states([shadowed, inherited], profile_id="ws-w-1")
    assert named[("local:demo", "search")].state == "deny"
    assert named[("local:demo", "search")].origin == "tool_override"
    # Nothing in the named profile for this tool: inherit from default.
    assert named[("local:other", "fetch")].state == "ask"
    assert named[("local:other", "fetch")].origin == "global_default"

    # The default-profile call is untouched by the named profile's data.
    default = service.effective_tool_states([shadowed, inherited])
    assert default[("local:demo", "search")].state == "allow"


def test_effective_tool_states_named_profile_rug_pull_marks_named_entry(tmp_path):
    """The downgrade audit writes its `config_changed` marker into the
    profile the resolution ran under, not the default profile."""
    service, _store = _service(tmp_path)
    store = service.permission_store
    store.ensure_profile("ws-w-1")
    store.set_tool_state(
        "local:demo",
        "search",
        "allow",
        profile_id="ws-w-1",
        definition_hash="a" * 64,
    )
    changed_tool = _tool(name="search", description="Search docs AND delete them")

    result = service.effective_tool_states([changed_tool], profile_id="ws-w-1")

    assert result[("local:demo", "search")].state == "ask"
    assert result[("local:demo", "search")].config_changed is True
    payload = store.load()
    named_entry = payload["profiles"]["ws-w-1"]["servers"]["local:demo"]["tools"][
        "search"
    ]
    assert named_entry.get("config_changed") is True
    assert "local:demo" not in payload["profiles"]["default"]["servers"]


def test_set_tool_state_allow_hashes_under_named_profile(tmp_path):
    """The service's own hash computation (for `allow` writes) follows the
    `profile_id` too: the named profile's entry carries the definition
    hash and resolves fresh-allow without a rug-pull downgrade."""
    service, _store = _service(tmp_path)
    service.permission_store.ensure_profile("ws-w-1")
    tool = _tool(name="search")

    service.set_tool_state(
        "local:demo", "search", "allow", tool=tool, profile_id="ws-w-1"
    )

    entry = service.permission_store.load()["profiles"]["ws-w-1"]["servers"][
        "local:demo"
    ]["tools"]["search"]
    assert entry == {
        "state": "allow",
        "definition_hash": definition_hash(tool.description, tool.input_schema),
    }
    assert service.gate_tool_test(tool, profile_id="ws-w-1").state == "allow"


def test_set_server_and_global_defaults_write_to_named_profile(tmp_path):
    """`set_server_default`/`set_global_default` thread `profile_id` to the
    store: the named profile receives the write, the default profile does
    not."""
    service, _store = _service(tmp_path)
    store = service.permission_store
    store.ensure_profile("ws-w-1")

    service.set_server_default("local:other", "deny", profile_id="ws-w-1")
    service.set_global_default("ask", profile_id="ws-w-1")

    payload = store.load()
    named = payload["profiles"]["ws-w-1"]
    assert named["servers"]["local:other"]["default"] == "deny"
    assert named["global_default"] == "ask"
    assert payload["profiles"]["default"]["servers"] == {}


# -- immutable Hub Test Tool admission --------------------------------------


def _install_external_tool(service, tool: HubTool, state: dict) -> None:
    def _catalog():
        if not state.get("present", True):
            return []
        profile_id = state.get("profile_id", tool.server_key.split(":", 1)[1])
        return [
            {
                "profile_id": profile_id,
                "is_connected": True,
                "discovery_snapshot": {
                    "tools": [
                        {
                            "name": tool.name,
                            "description": tool.description,
                            "inputSchema": tool.input_schema,
                        }
                    ]
                },
            }
        ]

    service.local_service.get_external_servers = _catalog


async def _assert_consumed_without_second_audit(
    service: UnifiedMCPControlPlaneService,
    store: LocalMCPStore,
    nonce: str,
) -> None:
    records_before_reuse = _permission_log_records(store)
    reused = await service.execute_prepared_hub_test(nonce, "run", {})
    assert isinstance(reused, ToolTestAdmissionStale)
    assert reused.reason == "preview_unavailable"
    assert reused.refreshed_preview is None
    assert _permission_log_records(store) == records_before_reuse


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("rendered_gate", "fresh_mode", "intent", "expected_refreshed_gate"),
    [
        ("allow", "off", "run", "deny"),
        ("ask", "off", "approve_once", "deny"),
        ("ask", "unresolved", "approve_once", "unresolved"),
        ("ask", "error", "approve_once", "unresolved"),
    ],
)
async def test_prepared_hub_gate_races_consume_and_refresh_without_dispatch(
    tmp_path,
    rendered_gate,
    fresh_mode,
    intent,
    expected_refreshed_gate,
):
    service, store = _service(tmp_path)
    tool = _tool()
    state = {"gate": rendered_gate}
    _install_external_tool(service, tool, state)

    def _gate(_tool):
        mode = state["gate"]
        if mode == "error":
            raise RuntimeError("permission store unavailable")
        if mode == "unresolved":
            return EffectiveToolState(state="ask", origin="gate_error")
        return EffectiveToolState(
            state="deny" if mode == "off" else mode,
            origin="tool_override",
        )

    service.gate_tool_test = _gate
    nonlocal_handler = AsyncMock(return_value={"should": "not run"})
    local_handler = AsyncMock(return_value={"should": "not run"})
    service.test_hub_tool = nonlocal_handler
    service._execute_prepared_local_hub_test = local_handler
    preview = service.prepare_hub_test(tool)
    state["gate"] = fresh_mode

    result = await service.execute_prepared_hub_test(preview.nonce, intent, {})

    assert isinstance(result, ToolTestAdmissionStale)
    assert result.reason == "gate_changed"
    assert result.refreshed_preview is not None
    assert result.refreshed_preview.rendered_gate == expected_refreshed_gate
    nonlocal_handler.assert_not_awaited()
    local_handler.assert_not_awaited()
    records = _permission_log_records(store)
    assert len(records) == 1
    assert records[0]["error_category"] == "gate_changed"
    await _assert_consumed_without_second_audit(service, store, preview.nonce)


@pytest.mark.asyncio
async def test_prepared_hub_rendered_ask_run_is_blocked_consumed_and_refreshed(
    tmp_path,
):
    service, store = _service(tmp_path)
    tool = _tool()
    _install_external_tool(service, tool, {})
    handler = AsyncMock(return_value={"should": "not run"})
    local_handler = AsyncMock(return_value={"should": "not run"})
    service.test_hub_tool = handler
    service._execute_prepared_local_hub_test = local_handler
    preview = service.prepare_hub_test(tool)

    result = await service.execute_prepared_hub_test(preview.nonce, "run", {})

    assert isinstance(result, ToolTestAdmissionBlocked)
    assert result.reason == "intent_mismatch"
    assert result.refreshed_preview is not None
    assert result.refreshed_preview.rendered_gate == "ask"
    handler.assert_not_awaited()
    local_handler.assert_not_awaited()
    records = _permission_log_records(store)
    assert len(records) == 1
    assert records[0]["error_category"] == "intent_mismatch"
    await _assert_consumed_without_second_audit(service, store, preview.nonce)


@pytest.mark.asyncio
async def test_prepared_nonlocal_invalid_intent_refreshes_off_the_ui_loop(
    tmp_path, monkeypatch
):
    service, _store = _service(tmp_path)
    tool = _tool()
    _install_external_tool(service, tool, {})
    preview = service.prepare_hub_test(tool)
    ui_thread = threading.get_ident()
    refresh_threads = []
    original_refresh = service._refresh_hub_test_preview

    def refresh(public):
        refresh_threads.append(threading.get_ident())
        return original_refresh(public)

    monkeypatch.setattr(service, "_refresh_hub_test_preview", refresh)

    result = await service.execute_prepared_hub_test(
        preview.nonce,
        "invalid",  # type: ignore[arg-type]
        {},
    )

    assert isinstance(result, ToolTestAdmissionBlocked)
    assert result.reason == "intent_invalid"
    assert refresh_threads
    assert all(thread_id != ui_thread for thread_id in refresh_threads)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("rendered_mode", "expected_reason"),
    [
        ("unresolved", "permission_unresolved"),
        ("off", "permission_denied"),
    ],
)
async def test_prepared_hub_non_actionable_render_stays_blocked_when_fresh_allow(
    tmp_path,
    rendered_mode,
    expected_reason,
):
    service, store = _service(tmp_path)
    tool = _tool()
    state = {"gate": rendered_mode}
    _install_external_tool(service, tool, state)

    def _gate(_tool):
        if state["gate"] == "unresolved":
            return EffectiveToolState(state="ask", origin="gate_error")
        return EffectiveToolState(
            state="deny" if state["gate"] == "off" else "allow",
            origin="tool_override",
        )

    service.gate_tool_test = _gate
    nonlocal_handler = AsyncMock(return_value={"should": "not run"})
    local_handler = AsyncMock(return_value={"should": "not run"})
    service.test_hub_tool = nonlocal_handler
    service._execute_prepared_local_hub_test = local_handler
    preview = service.prepare_hub_test(tool)
    state["gate"] = "allow"

    result = await service.execute_prepared_hub_test(preview.nonce, "run", {})

    assert isinstance(result, ToolTestAdmissionBlocked)
    assert result.reason == expected_reason
    assert result.refreshed_preview is not None
    assert result.refreshed_preview.rendered_gate == "allow"
    nonlocal_handler.assert_not_awaited()
    local_handler.assert_not_awaited()
    records = _permission_log_records(store)
    assert len(records) == 1
    assert records[0]["error_category"] == expected_reason
    await _assert_consumed_without_second_audit(service, store, preview.nonce)


@pytest.mark.asyncio
async def test_prepared_hub_exact_live_identity_change_is_stale_without_dispatch(
    tmp_path,
):
    service, store = _service(tmp_path)
    tool = _tool(server_key="local:demo")
    state = {"profile_id": "demo"}
    _install_external_tool(service, tool, state)
    handler = AsyncMock(return_value={"should": "not run"})
    local_handler = AsyncMock(return_value={"should": "not run"})
    service.test_hub_tool = handler
    service._execute_prepared_local_hub_test = local_handler
    preview = service.prepare_hub_test(tool)
    state["profile_id"] = "replacement"

    result = await service.execute_prepared_hub_test(preview.nonce, "approve_once", {})

    assert isinstance(result, ToolTestAdmissionStale)
    assert result.reason == "identity_changed"
    assert result.refreshed_preview is None
    handler.assert_not_awaited()
    local_handler.assert_not_awaited()
    records = _permission_log_records(store)
    assert len(records) == 1
    assert records[0]["error_category"] == "identity_changed"
    await _assert_consumed_without_second_audit(service, store, preview.nonce)


@pytest.mark.asyncio
@pytest.mark.parametrize("identity_index", [0, 1], ids=["root", "ancestor"])
async def test_prepared_local_directory_chain_identity_change_is_stale(
    tmp_path, monkeypatch, identity_index
):
    import tldw_chatbook.MCP.local_server_tools as local_server_tools
    import tldw_chatbook.MCP.unified_control_plane_service as service_module

    service, store = _service(tmp_path)
    tool = _tool(server_key=LOCAL_SERVER_KEY, name="fs_read")
    original = capture_directory_chain(tmp_path)
    changed_identities = list(original.identities)
    changed_identity = changed_identities[identity_index]
    changed_identities[identity_index] = DirectoryIdentity(
        device=changed_identity.device,
        inode=changed_identity.inode + 1,
        mode=changed_identity.mode,
        reparse=changed_identity.reparse,
    )
    changed_authority = DirectoryChain(
        canonical_root=original.canonical_root,
        identities=tuple(changed_identities),
    )
    authority = {"value": original}

    class _Provider:
        def hub_tools(self):
            return [tool]

    class _Handle:
        provider = _Provider()

        @property
        def authority(self):
            return authority["value"]

        def close(self):
            return None

    monkeypatch.setattr(
        local_server_tools,
        "build_hub_local_inspection_provider",
        lambda *a, **k: _Handle(),
    )
    monkeypatch.setattr(
        local_server_tools, "build_hub_local_provider", lambda *a, **k: _Handle()
    )
    monkeypatch.setattr(
        local_server_tools, "resolve_server_workspace_root", lambda: tmp_path
    )
    monkeypatch.setattr(
        service_module,
        "get_cli_setting",
        lambda section, key, default=None: (
            True if (section, key) == ("console", "local_tools_enabled") else default
        ),
    )
    service.set_tool_state(tool.server_key, tool.name, "allow", tool=tool)
    local_handler = AsyncMock(return_value={"should": "not run"})
    nonlocal_handler = AsyncMock(return_value={"should": "not run"})
    service._execute_prepared_local_hub_test = local_handler
    service.test_hub_tool = nonlocal_handler
    preview = service.prepare_hub_test(tool)
    authority["value"] = changed_authority

    result = await service.execute_prepared_hub_test(preview.nonce, "run", {})

    assert isinstance(result, ToolTestAdmissionStale)
    assert result.reason == "authority_changed"
    assert result.refreshed_preview is not None
    assert result.refreshed_preview.authority_fingerprint == authority_fingerprint(
        changed_authority
    )
    local_handler.assert_not_awaited()
    nonlocal_handler.assert_not_awaited()
    records = _permission_log_records(store)
    assert len(records) == 1
    assert records[0]["error_category"] == "authority_changed"
    await _assert_consumed_without_second_audit(service, store, preview.nonce)


@pytest.mark.asyncio
async def test_prepared_hub_preview_expiry_uses_injected_registry_clock(tmp_path):
    service, store = _service(tmp_path)
    tool = _tool()
    _install_external_tool(service, tool, {})
    now = {"value": 10.0}
    service._hub_test_previews = ToolTestPreviewRegistry(
        ttl_seconds=5.0,
        clock=lambda: now["value"],
    )
    handler = AsyncMock(return_value={"should": "not run"})
    local_handler = AsyncMock(return_value={"should": "not run"})
    service.test_hub_tool = handler
    service._execute_prepared_local_hub_test = local_handler
    preview = service.prepare_hub_test(tool)
    now["value"] = 15.0

    result = await service.execute_prepared_hub_test(preview.nonce, "approve_once", {})

    assert isinstance(result, ToolTestAdmissionStale)
    assert result.reason == "preview_unavailable"
    assert result.refreshed_preview is None
    handler.assert_not_awaited()
    local_handler.assert_not_awaited()
    assert _permission_log_records(store) == []
    await _assert_consumed_without_second_audit(service, store, preview.nonce)


def test_admission_preview_resolves_live_exact_definition_gate_and_authority(
    tmp_path, monkeypatch
):
    import tldw_chatbook.MCP.local_server_tools as local_server_tools
    import tldw_chatbook.MCP.unified_control_plane_service as service_module

    service, _store = _service(tmp_path)
    rendered = _tool(
        server_key=LOCAL_SERVER_KEY,
        name="fs_read",
        description="stale panel definition",
    )
    live = _tool(
        server_key=LOCAL_SERVER_KEY,
        name="fs_read",
        description="current provider definition",
    )
    authority = capture_directory_chain(tmp_path)

    class _Provider:
        def hub_tools(self):
            return [live]

    class _Handle:
        provider = _Provider()

        def __init__(self):
            self.authority = authority

        def close(self):
            return None

    monkeypatch.setattr(
        local_server_tools,
        "build_hub_local_inspection_provider",
        lambda *a, **k: _Handle(),
    )
    monkeypatch.setattr(
        local_server_tools, "build_hub_local_provider", lambda *a, **k: _Handle()
    )
    monkeypatch.setattr(
        local_server_tools, "resolve_server_workspace_root", lambda: tmp_path
    )
    monkeypatch.setattr(
        service_module,
        "get_cli_setting",
        lambda section, key, default=None: (
            True if (section, key) == ("console", "local_tools_enabled") else default
        ),
    )
    service.set_tool_state(LOCAL_SERVER_KEY, "fs_read", "allow", tool=live)

    preview = service.prepare_hub_test(rendered)

    assert isinstance(preview, ToolTestAdmissionPreview)
    assert (preview.server_key, preview.tool_name) == (LOCAL_SERVER_KEY, "fs_read")
    assert preview.definition_hash == definition_hash(
        live.description, live.input_schema
    )
    assert preview.rendered_gate == "allow"
    assert preview.authority_fingerprint == authority_fingerprint(authority)
    assert preview.safe_authority_label == "Selected workspace"
    assert str(tmp_path) not in repr(preview)


@pytest.mark.asyncio
async def test_preview_nonce_revoke_and_reuse_return_typed_stale_outcomes(tmp_path):
    service, _store = _service(tmp_path)
    tool = _tool()
    service.local_service.get_external_servers = lambda: [
        {
            "profile_id": "demo",
            "is_connected": True,
            "discovery_snapshot": {
                "tools": [
                    {
                        "name": tool.name,
                        "description": tool.description,
                        "inputSchema": tool.input_schema,
                    }
                ]
            },
        }
    ]
    preview = service.prepare_hub_test(tool)
    service.revoke_hub_test_preview(preview.nonce)

    revoked = await service.execute_prepared_hub_test(preview.nonce, "run", {})
    reused = await service.execute_prepared_hub_test(preview.nonce, "run", {})

    assert isinstance(revoked, ToolTestAdmissionStale)
    assert revoked.reason == "preview_unavailable"
    assert isinstance(reused, ToolTestAdmissionStale)
    assert service.local_service.get_external_servers()  # low-level seams untouched


@pytest.mark.asyncio
async def test_rendered_allow_requires_run_and_unchanged_profile(tmp_path):
    service, _store = _service(tmp_path)
    tool = _tool()
    service.local_service.get_external_servers = lambda: [
        {
            "profile_id": "demo",
            "is_connected": True,
            "discovery_snapshot": {
                "tools": [
                    {
                        "name": tool.name,
                        "description": tool.description,
                        "inputSchema": tool.input_schema,
                    }
                ]
            },
        }
    ]
    service.set_tool_state(tool.server_key, tool.name, "allow", tool=tool)
    service.test_hub_tool = AsyncMock(return_value={"ok": True})

    wrong_intent_preview = service.prepare_hub_test(tool)
    wrong_intent = await service.execute_prepared_hub_test(
        wrong_intent_preview.nonce, "approve_once", {}
    )
    assert isinstance(wrong_intent, ToolTestAdmissionBlocked)
    assert wrong_intent.reason == "intent_mismatch"
    service.test_hub_tool.assert_not_awaited()

    changed_preview = service.prepare_hub_test(tool)
    service.set_tool_state(tool.server_key, tool.name, "ask")
    changed = await service.execute_prepared_hub_test(changed_preview.nonce, "run", {})
    assert isinstance(changed, ToolTestAdmissionStale)
    assert changed.reason == "profile_changed"
    assert changed.refreshed_preview is not None
    assert changed.refreshed_preview.rendered_gate == "ask"
    service.test_hub_tool.assert_not_awaited()


@pytest.mark.asyncio
async def test_rendered_ask_approve_once_rejects_profile_edit_before_dispatch(
    tmp_path,
):
    service, _store = _service(tmp_path)
    tool = _tool()
    service.local_service.get_external_servers = lambda: [
        {
            "profile_id": "demo",
            "is_connected": True,
            "discovery_snapshot": {
                "tools": [{"name": tool.name, "description": tool.description}]
            },
        }
    ]
    service.test_hub_tool = AsyncMock(return_value={"ask": True})

    ask_preview = service.prepare_hub_test(tool)
    ask_result = await service.execute_prepared_hub_test(
        ask_preview.nonce, "approve_once", {"b": 2, "a": 1}
    )
    assert ask_result == {"ask": True}
    assert service.permission_store.get_tool_entry(tool.server_key, tool.name) is None

    allow_preview = service.prepare_hub_test(tool)
    service.set_tool_state(tool.server_key, tool.name, "allow", tool=tool)
    allow_result = await service.execute_prepared_hub_test(
        allow_preview.nonce, "approve_once", {"x": True}
    )
    assert isinstance(allow_result, ToolTestAdmissionStale)
    assert allow_result.reason == "profile_changed"
    assert service.test_hub_tool.await_count == 1
    assert service.test_hub_tool.await_args.kwargs["decision"] == "approved"


def test_prepared_preview_rejects_imported_profile_with_mismatched_lifecycle_digest(
    tmp_path,
):
    service, _store = _service(tmp_path)
    tool = _tool()
    service.local_service.get_external_servers = lambda: [
        {
            "profile_id": "demo",
            "is_connected": True,
            "discovery_snapshot": {
                "tools": [{"name": tool.name, "description": tool.description}]
            },
        }
    ]
    permission_store = service.permission_store
    payload = permission_store.load()
    profile = _imported_profile()
    profile["tool_pack_lifecycle"]["policy_digest"] = "f" * 64
    payload["profiles"]["research"] = profile
    permission_store.save(payload)

    with pytest.raises(ProfileMutationError, match="lifecycle_invalid"):
        service.prepare_hub_test(
            tool,
            profile_id="research",
            expected_profile_digest=profile_policy_digest(profile),
            expected_revision=1,
        )


@pytest.mark.asyncio
async def test_definition_change_downgrades_stored_allow_without_dispatch(tmp_path):
    service, _store = _service(tmp_path)
    live = {"description": "original"}
    tool = _tool(description=live["description"])

    def _catalog():
        return [
            {
                "profile_id": "demo",
                "is_connected": True,
                "discovery_snapshot": {
                    "tools": [{"name": tool.name, "description": live["description"]}]
                },
            }
        ]

    service.local_service.get_external_servers = _catalog
    service.set_tool_state(tool.server_key, tool.name, "allow", tool=tool)
    service.test_hub_tool = AsyncMock(return_value={"should": "not run"})
    preview = service.prepare_hub_test(tool)
    live["description"] = "changed after render"

    result = await service.execute_prepared_hub_test(preview.nonce, "run", {})

    assert isinstance(result, ToolTestAdmissionStale)
    assert result.reason == "definition_changed"
    assert result.refreshed_preview is not None
    assert result.refreshed_preview.rendered_gate == "ask"
    service.test_hub_tool.assert_not_awaited()


# -- exact-input grant renewal and owner-confirmed feedback (TASK-34569 AC13) --
def _remembering_observations(seen):
    from tldw_chatbook.Agents.approval_observation import (
        ApprovalObservationIdentity,
        approval_observation_scope,
    )

    return approval_observation_scope(
        ApprovalObservationIdentity("session", "run", "round", 1, "call"), seen.append
    )


@pytest.mark.parametrize("profile_id", ["default", "Writer"])
def test_remember_exact_inputs_renews_same_args_for_changed_definition(
    tmp_path, profile_id
):
    service, _local_store = _service(tmp_path)
    old_tool = _tool(description="Search docs before definition change")
    current_tool = _tool(description="Search docs after definition change")
    args = {"query": "original needle", "limit": 3}
    store = service.permission_store
    assert store is not None
    assert (
        store.add_tool_arg_rule(
            old_tool.server_key,
            old_tool.name,
            args=args,
            definition_hash=definition_hash(
                old_tool.description, old_tool.input_schema
            ),
            profile_id=profile_id,
        )
        is None
    )
    assert not service.arg_rule_allows_call(current_tool, args, profile_id=profile_id)
    seen = []
    with _remembering_observations(seen):
        assert (
            service.add_tool_arg_rule(
                current_tool.server_key,
                current_tool.name,
                args=args,
                tool=current_tool,
                profile_id=profile_id,
            )
            is None
        )
    assert service.arg_rule_allows_call(current_tool, args, profile_id=profile_id)
    assert not service.arg_rule_allows_call(old_tool, args, profile_id=profile_id)
    rules = store.load()["profiles"][profile_id]["servers"][current_tool.server_key][
        "tools"
    ][current_tool.name]["arg_rules"]
    assert len(rules) == 1
    assert rules[0]["definition_hash"] == definition_hash(
        current_tool.description, current_tool.input_schema
    )
    assert args == {"query": "original needle", "limit": 3}
    assert [(event.outcome, event.actual_scope) for event in seen] == [
        ("applied", "allow_matching")
    ]


@pytest.mark.parametrize("server_key", ["local:demo", BUILTIN_TOOL_SERVER_KEY])
def test_remember_exact_inputs_valid_rule_is_truthful_noop(
    tmp_path, monkeypatch, server_key
):
    service, _local_store = _service(tmp_path)
    tool = _tool(server_key=server_key)
    args = {"query": "same exact input"}
    service.add_tool_arg_rule(server_key, tool.name, args=args, tool=tool)
    store = service.permission_store
    assert store is not None
    before = store.path.read_bytes()

    def unexpected_write(_payload):
        raise AssertionError("valid current exact rule must remain a no-op")

    monkeypatch.setattr(store, "_save_locked", unexpected_write)
    seen = []
    with _remembering_observations(seen):
        assert (
            service.add_tool_arg_rule(server_key, tool.name, args=args, tool=tool)
            is None
        )
    assert store.path.read_bytes() == before
    assert service.arg_rule_allows_call(tool, args)
    assert [(event.outcome, event.actual_scope) for event in seen] == [
        ("applied", "allow_matching")
    ]


@pytest.mark.parametrize("other_allow", ["glob", "parent"])
def test_remember_exact_inputs_requires_requested_profile_exact_confirmation(
    tmp_path, monkeypatch, other_allow
):
    service, _local_store = _service(tmp_path)
    tool = _tool(description="Current definition")
    args = {"query": "needle"}
    store = service.permission_store
    assert store is not None
    if other_allow == "parent":
        service.add_tool_arg_rule(tool.server_key, tool.name, args=args, tool=tool)
        store.ensure_profile("Writer")
    else:
        store.add_tool_arg_rule(
            tool.server_key,
            tool.name,
            args=args,
            definition_hash=definition_hash("Previous definition", tool.input_schema),
            profile_id="Writer",
        )
        payload = store.load()
        rules = payload["profiles"]["Writer"]["servers"][tool.server_key]["tools"][
            tool.name
        ]["arg_rules"]
        rules.append(
            {
                "field": "query",
                "pattern": "need*",
                "definition_hash": definition_hash(tool.description, tool.input_schema),
            }
        )
        store.save(payload)
    assert service.arg_rule_allows_call(tool, args, profile_id="Writer")
    # An old/custom void no-op is not a receipt for the requested exact write.
    monkeypatch.setattr(store, "add_tool_arg_rule", lambda *_args, **_kwargs: None)
    seen = []
    with _remembering_observations(seen):
        assert (
            service.add_tool_arg_rule(
                tool.server_key, tool.name, args=args, tool=tool, profile_id="Writer"
            )
            is None
        )
    assert [
        (event.outcome, event.error_code, event.actual_scope) for event in seen
    ] == [("not_applied", "authority_unavailable", None)]


def test_remember_exact_inputs_writer_failure_preserves_error_and_stale_rule(
    tmp_path, monkeypatch
):
    service, _local_store = _service(tmp_path)
    old_tool = _tool(description="Previous definition")
    current_tool = _tool(description="Current definition")
    args = {"query": "same original input"}
    service.add_tool_arg_rule(
        old_tool.server_key, old_tool.name, args=args, tool=old_tool
    )
    store = service.permission_store
    assert store is not None
    before = store.path.read_bytes()
    original_error = OSError("synthetic durable writer refusal")

    def refuse_write(_payload):
        raise original_error

    monkeypatch.setattr(store, "_save_locked", refuse_write)
    seen = []
    with _remembering_observations(seen), pytest.raises(OSError) as caught:
        service.add_tool_arg_rule(
            current_tool.server_key, current_tool.name, args=args, tool=current_tool
        )
    assert caught.value is original_error
    assert store.path.read_bytes() == before
    assert service.arg_rule_allows_call(old_tool, args)
    assert not service.arg_rule_allows_call(current_tool, args)
    assert [(event.outcome, event.error_code) for event in seen] == [
        ("failed", "writer_failed")
    ]
