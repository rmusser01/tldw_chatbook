"""Tests for the schema-versioned MCP permission store (Phase 4, Task 1).

Covers: fresh-default payload shape, corrupt/unknown-version backup-and-reset
policy, kill switch + global default round-trips, server/tool state
set/inherit-prune semantics, the allow-requires-hash guard, the
config_changed clearing/marking contract, and the atomic-write pattern.
"""

from __future__ import annotations

import json

import pytest

from tldw_chatbook.MCP.permission_store import (
    DEFAULT_GLOBAL,
    SCHEMA_VERSION,
    STORE_STATES,
    MCPPermissionStore,
    PermissionStoreSnapshotError,
    definition_hash,
)


def _fresh_payload_shape() -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "kill_switch": False,
        "profiles": {
            "default": {
                "global_default": DEFAULT_GLOBAL,
                "servers": {},
            }
        },
    }


def test_load_returns_fresh_default_payload_when_file_missing(tmp_path):
    store = MCPPermissionStore(tmp_path / "mcp_permissions.json")

    payload = store.load()

    assert payload["schema_version"] == 1
    assert payload["kill_switch"] is False
    assert payload["profiles"]["default"]["global_default"] == "ask"
    assert payload["profiles"]["default"]["servers"] == {}
    assert not (tmp_path / "mcp_permissions.json").exists()


@pytest.mark.parametrize(
    "raw",
    [
        b"{",
        b'{"schema_version":99}',
        b'{"schema_version":1,"profiles":null}',
    ],
)
def test_strict_snapshot_rejects_without_touching_bytes(tmp_path, raw):
    """Reject invalid strict snapshots without invoking legacy recovery."""
    path = tmp_path / "mcp_permissions.json"
    path.write_bytes(raw)

    with pytest.raises(PermissionStoreSnapshotError):
        MCPPermissionStore(path).read_snapshot_strict()

    assert path.read_bytes() == raw
    assert not path.with_suffix(".json.bak").exists()


@pytest.mark.parametrize(
    "raw, category",
    [
        (b"{", "invalid_json"),
        (
            b'{"schema_version":1,"schema_version":1,"kill_switch":false,'
            b'"profiles":{"default":{"global_default":"ask","servers":{}}}}',
            "duplicate_key",
        ),
        (
            b'{"schema_version":99,"kill_switch":false,"profiles":{}}',
            "invalid_shape",
        ),
    ],
)
def test_profile_inventory_snapshot_rejects_global_corruption_without_recovery(
    tmp_path, raw, category
):
    """The UI inventory seam must never synthesize actionable defaults."""
    path = tmp_path / "mcp_permissions.json"
    path.write_bytes(raw)

    with pytest.raises(PermissionStoreSnapshotError, match=category):
        MCPPermissionStore(path).read_profile_inventory_snapshot()

    assert path.read_bytes() == raw
    assert not path.with_suffix(".json.bak").exists()


def test_profile_inventory_snapshot_exposes_only_lifecycle_invalid_profiles(tmp_path):
    """A policy-valid row with bad lifecycle metadata stays inspectable."""
    path = tmp_path / "mcp_permissions.json"
    payload = _fresh_payload_shape()
    payload["profiles"]["broken"] = {
        "servers": {},
        "profile_kind": "tool_pack_imported",
    }
    path.write_text(json.dumps(payload), encoding="utf-8")

    snapshot = MCPPermissionStore(path).read_profile_inventory_snapshot()

    assert snapshot.payload["profiles"]["broken"]["profile_kind"] == (
        "tool_pack_imported"
    )
    assert path.read_text(encoding="utf-8") == json.dumps(payload)


def test_profile_inventory_snapshot_accepts_legacy_hash_free_allow_null(tmp_path):
    """A hash-free Allow written by older releases remains valid authority."""
    path = tmp_path / "mcp_permissions.json"
    payload = _fresh_payload_shape()
    payload["profiles"]["default"]["servers"] = {
        "agent:builtin": {
            "tools": {
                "calculator": {
                    "state": "allow",
                    "definition_hash": None,
                }
            }
        }
    }
    path.write_text(json.dumps(payload), encoding="utf-8")

    strict = MCPPermissionStore(path).read_snapshot_strict()
    inventory = MCPPermissionStore(path).read_profile_inventory_snapshot()

    assert (
        strict.payload["profiles"]["default"]["servers"]["agent:builtin"]["tools"][
            "calculator"
        ]["definition_hash"]
        is None
    )
    assert inventory.payload == strict.payload


def test_profile_inventory_snapshot_fails_closed_on_io_error(tmp_path, monkeypatch):
    store = MCPPermissionStore(tmp_path / "mcp_permissions.json")

    def fail_read(_path):
        raise PermissionError("unavailable")

    monkeypatch.setattr(type(store.path), "read_bytes", fail_read)

    with pytest.raises(PermissionStoreSnapshotError, match="io_error"):
        store.read_profile_inventory_snapshot()


@pytest.mark.parametrize("raw", [b"{", b'{"schema_version":99}'])
def test_raw_getters_do_not_recover_invalid_store(tmp_path, raw):
    """Inspection uses read-only recovery rather than legacy file backup."""
    path = tmp_path / "mcp_permissions.json"
    path.write_bytes(raw)
    store = MCPPermissionStore(path)

    assert store.get_global_default() == DEFAULT_GLOBAL
    assert store.get_server_entry("local:docs") is None
    assert store.get_tool_entry("local:docs", "search") is None
    assert path.read_bytes() == raw
    assert not path.with_suffix(".json.bak").exists()


def test_strict_snapshot_wraps_deeply_nested_json_errors(tmp_path):
    """A malformed deep document remains a typed, non-mutating failure."""
    raw = b"[" * 10_000 + b"0" + b"]" * 10_000
    path = tmp_path / "mcp_permissions.json"
    path.write_bytes(raw)

    with pytest.raises(PermissionStoreSnapshotError):
        MCPPermissionStore(path).read_snapshot_strict()

    assert path.read_bytes() == raw


def test_strict_snapshot_rejects_float_schema_version(tmp_path):
    """The strict schema authority accepts integer schema version 1 only."""
    path = tmp_path / "mcp_permissions.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1.0,
                "kill_switch": False,
                "profiles": _fresh_payload_shape()["profiles"],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(PermissionStoreSnapshotError):
        MCPPermissionStore(path).read_snapshot_strict()


def test_load_backs_up_corrupt_json_and_returns_fresh_default(tmp_path):
    path = tmp_path / "mcp_permissions.json"
    path.write_text("{not valid json", encoding="utf-8")

    store = MCPPermissionStore(path)
    payload = store.load()

    assert payload == _fresh_payload_shape()
    backup_path = tmp_path / "mcp_permissions.json.bak"
    assert backup_path.exists()
    assert backup_path.read_text(encoding="utf-8") == "{not valid json"
    assert not path.exists()


def test_load_backs_up_non_dict_json_and_returns_fresh_default(tmp_path):
    path = tmp_path / "mcp_permissions.json"
    path.write_text(json.dumps(["not", "a", "dict"]), encoding="utf-8")

    store = MCPPermissionStore(path)
    payload = store.load()

    assert payload == _fresh_payload_shape()
    assert (tmp_path / "mcp_permissions.json.bak").exists()
    assert not path.exists()


def test_load_backs_up_unknown_schema_version_and_returns_fresh_default(tmp_path):
    path = tmp_path / "mcp_permissions.json"
    path.write_text(
        json.dumps({"schema_version": 2, "kill_switch": True}), encoding="utf-8"
    )

    store = MCPPermissionStore(path)
    payload = store.load()

    assert payload == _fresh_payload_shape()
    backup_path = tmp_path / "mcp_permissions.json.bak"
    assert backup_path.exists()
    assert json.loads(backup_path.read_text(encoding="utf-8"))["schema_version"] == 2
    assert not path.exists()


def test_load_backup_replaces_prior_bak_file(tmp_path):
    path = tmp_path / "mcp_permissions.json"
    backup_path = tmp_path / "mcp_permissions.json.bak"
    backup_path.write_text("stale backup contents", encoding="utf-8")
    path.write_text("still not json", encoding="utf-8")

    store = MCPPermissionStore(path)
    store.load()

    assert backup_path.read_text(encoding="utf-8") == "still not json"


def test_kill_switch_round_trip(tmp_path):
    store = MCPPermissionStore(tmp_path / "mcp_permissions.json")

    assert store.get_kill_switch() is False

    store.set_kill_switch(True)

    assert store.get_kill_switch() is True
    on_disk = json.loads(
        (tmp_path / "mcp_permissions.json").read_text(encoding="utf-8")
    )
    assert on_disk["kill_switch"] is True


def test_global_default_validates_and_round_trips(tmp_path):
    store = MCPPermissionStore(tmp_path / "mcp_permissions.json")

    assert store.get_global_default() == "ask"

    store.set_global_default("deny")

    assert store.get_global_default() == "deny"

    with pytest.raises(ValueError):
        store.set_global_default("nonsense")


def test_raw_getters_read_the_requested_profile_without_seeding(tmp_path):
    """Profile-specific inspection must not read from or create ``default``."""
    path = tmp_path / "mcp_permissions.json"
    store = MCPPermissionStore(path)
    store.ensure_profile("portable")
    store.set_global_default("deny", profile_id="portable")
    store.set_server_default("local:docs", "ask", profile_id="portable")
    store.set_tool_state(
        "local:docs", "search", "allow", definition_hash="a" * 64, profile_id="portable"
    )
    before_bytes = path.read_bytes()

    assert store.get_global_default(profile_id="portable") == "deny"
    assert (
        store.get_server_entry("local:docs", profile_id="portable")["default"] == "ask"
    )
    assert (
        store.get_tool_entry("local:docs", "search", profile_id="portable")["state"]
        == "allow"
    )
    assert store.get_server_entry("local:missing", profile_id="unseeded") is None
    assert path.read_bytes() == before_bytes


def test_set_server_default_and_inherit_prunes_entry(tmp_path):
    store = MCPPermissionStore(tmp_path / "mcp_permissions.json")
    server_key = "local:demo-server"

    assert store.get_server_entry(server_key) is None

    store.set_server_default(server_key, "allow")

    entry = store.get_server_entry(server_key)
    assert entry is not None
    assert entry["default"] == "allow"

    store.set_server_default(server_key, None)

    assert store.get_server_entry(server_key) is None


def test_set_tool_state_and_inherit_prunes_entry(tmp_path):
    store = MCPPermissionStore(tmp_path / "mcp_permissions.json")
    server_key = "local:demo-server"

    assert store.get_tool_entry(server_key, "search") is None

    store.set_tool_state(server_key, "search", "ask")

    tool_entry = store.get_tool_entry(server_key, "search")
    assert tool_entry is not None
    assert tool_entry["state"] == "ask"

    store.set_tool_state(server_key, "search", None)

    assert store.get_tool_entry(server_key, "search") is None
    # Pruning the sole tool must also prune the now-empty server entry.
    assert store.get_server_entry(server_key) is None


def test_set_tool_state_inherit_prunes_tool_but_keeps_server_default(tmp_path):
    store = MCPPermissionStore(tmp_path / "mcp_permissions.json")
    server_key = "local:demo-server"

    store.set_server_default(server_key, "ask")
    store.set_tool_state(server_key, "search", "allow", definition_hash="a" * 64)

    store.set_tool_state(server_key, "search", None)

    assert store.get_tool_entry(server_key, "search") is None
    entry = store.get_server_entry(server_key)
    assert entry is not None
    assert entry["default"] == "ask"


def test_set_tool_state_allow_without_hash_raises_value_error(tmp_path):
    store = MCPPermissionStore(tmp_path / "mcp_permissions.json")

    with pytest.raises(ValueError):
        store.set_tool_state("local:demo-server", "search", "allow")

    with pytest.raises(ValueError):
        store.set_tool_state(
            "local:demo-server", "search", "allow", definition_hash="not-a-sha256"
        )


def test_set_tool_state_allow_stores_hash_and_clears_config_changed(tmp_path):
    store = MCPPermissionStore(tmp_path / "mcp_permissions.json")
    server_key = "local:demo-server"

    store.set_tool_state(server_key, "search", "ask")
    assert store.mark_config_changed(server_key, "search") is True
    tool_entry = store.get_tool_entry(server_key, "search")
    assert tool_entry.get("config_changed") is True

    store.set_tool_state(server_key, "search", "allow", definition_hash="a" * 64)

    tool_entry = store.get_tool_entry(server_key, "search")
    assert tool_entry["state"] == "allow"
    assert tool_entry["definition_hash"] == "a" * 64
    assert "config_changed" not in tool_entry


def test_no_stateless_marker_on_missing_or_rule_only_entry(tmp_path):
    store = MCPPermissionStore(tmp_path / "permissions.json")
    key = "local:demo", "search"
    assert not store.mark_config_changed(*key, profile_id="absent")
    assert not store.path.exists()
    store.add_tool_arg_rule(*key, args={"q": "docs"}, definition_hash="b" * 64)
    original = store.path.read_bytes()
    assert not store.mark_config_changed(*key)
    assert store.path.read_bytes() == original
    store.read_snapshot_strict()


@pytest.mark.parametrize("replacement", [None, "ask", "deny", "allow"])
def test_stale_downgrade_cannot_mark_removed_or_reapproved_grants(
    tmp_path, replacement
):
    store = MCPPermissionStore(tmp_path / "permissions.json")
    key = "local:demo", "search"
    store.set_tool_state(*key, "allow", definition_hash="a" * 64)
    current_hash = "b" * 64
    store.set_tool_state(
        *key,
        replacement,
        definition_hash=current_hash if replacement == "allow" else None,
    )
    original = store.path.read_bytes()
    assert not store.mark_config_changed(*key, current_definition_hash=current_hash)
    assert store.path.read_bytes() == original
    store.read_snapshot_strict()


def test_marker_repair_preserves_rules_denials_and_inheritance(tmp_path):
    store = MCPPermissionStore(tmp_path / "permissions.json")
    key = "local:demo", "search"
    store.set_tool_state(*key, "allow", definition_hash="a" * 64)
    store.set_tool_state("local:demo", "blocked", "deny")
    store.set_kill_switch(True)
    store.add_tool_arg_rule(
        *key, args={"q": "docs"}, definition_hash="b" * 64, profile_id="research"
    )
    original_rules = store.get_tool_entry(*key, profile_id="research")
    payload = store.load()
    tools = payload["profiles"]["research"]["servers"]["local:demo"]["tools"]
    tools["search"]["config_changed"] = True
    tools["blocked"] = {"config_changed": True}
    payload["profiles"]["other"] = {
        "servers": {"local:demo": {"tools": {"search": {"config_changed": True}}}}
    }
    store.save(payload)
    with pytest.raises(PermissionStoreSnapshotError, match="invalid_shape"):
        store.read_snapshot_strict()

    assert store.repair_incomplete_config_markers()
    store.read_snapshot_strict()
    assert store.get_kill_switch() is True
    assert store.get_tool_entry(*key, profile_id="research") == original_rules
    assert store.get_tool_entry(*key, profile_id="other") is None
    assert store.get_tool_entry(*key) == {
        "state": "allow",
        "definition_hash": "a" * 64,
        "config_changed": True,
    }
    assert store.get_tool_entry("local:demo", "blocked", profile_id="research") is None
    assert store.get_tool_entry("local:demo", "blocked")["state"] == "deny"
    repaired = store.path.read_bytes()
    assert not store.repair_incomplete_config_markers()
    assert store.path.read_bytes() == repaired


@pytest.mark.parametrize("fallback", ["ask", "deny", "allow"])
def test_marker_repair_respects_more_specific_server_policy(tmp_path, fallback):
    store = MCPPermissionStore(tmp_path / "permissions.json")
    key = "local:demo", "search"
    store.set_tool_state(*key, "allow", definition_hash="a" * 64)
    payload = store.load()
    payload["profiles"]["named"] = {
        "servers": {
            "local:demo": {
                "default": fallback,
                "tools": {"search": {"config_changed": True}},
            }
        }
    }
    store.save(payload)

    assert store.repair_incomplete_config_markers()
    store.read_snapshot_strict()
    assert "config_changed" not in store.get_tool_entry(*key)
    entry = store.get_tool_entry(*key, profile_id="named")
    assert entry == ({"state": "ask"} if fallback == "allow" else None)


@pytest.mark.parametrize(
    "damage",
    [
        "unknown",
        "false",
        "duplicate",
        "bad_json",
        "bad_profile",
        "empty_name",
        "hash_free",
        "default",
    ],
)
def test_marker_repair_never_resets_or_partially_repairs_other_damage(tmp_path, damage):
    store = MCPPermissionStore(tmp_path / "permissions.json")
    payload = _fresh_payload_shape()
    entry = {"config_changed": True}
    payload["profiles"]["named"] = {
        "servers": {"local:demo": {"tools": {"search": entry}}}
    }
    server = payload["profiles"]["named"]["servers"]["local:demo"]
    if damage == "empty_name":
        server["tools"] = {"": entry}
    elif damage == "hash_free":
        payload["profiles"]["named"]["servers"] = {"agent:builtin": server}
    elif damage == "default":
        payload["profiles"]["default"]["servers"] = payload["profiles"].pop("named")[
            "servers"
        ]
    elif damage == "unknown":
        entry["unknown"] = True
    elif damage == "false":
        entry["config_changed"] = False
    elif damage == "bad_profile":
        payload["profiles"]["bad"] = {"servers": None}
    raw = json.dumps(payload)
    if damage == "duplicate":
        raw = raw.replace(
            '"schema_version": 1', '"schema_version": 1, "schema_version": 1'
        )
    if damage == "bad_json":
        raw = raw[:-1]
    store.path.write_bytes(raw.encode())
    assert not store.repair_incomplete_config_markers()
    assert store.path.read_bytes() == raw.encode()
    with pytest.raises(PermissionStoreSnapshotError):
        store.read_snapshot_strict()


def test_mark_config_changed_returns_true_then_false(tmp_path):
    store = MCPPermissionStore(tmp_path / "mcp_permissions.json")
    server_key = "local:demo-server"
    store.set_tool_state(server_key, "search", "allow", definition_hash="a" * 64)

    first = store.mark_config_changed(server_key, "search")
    second = store.mark_config_changed(server_key, "search")

    assert first is True
    assert second is False


def test_mark_config_changed_second_call_does_not_rewrite_file(tmp_path):
    """Perf: the control plane calls `mark_config_changed()` on every
    resolution pass for every tool that already carries the marker (any
    ⚠ tool in the catalog) -- the second-and-later calls must be a no-op
    read, not a load()+save() that rewrites the store file every time."""
    path = tmp_path / "mcp_permissions.json"
    store = MCPPermissionStore(path)
    server_key = "local:demo-server"
    store.set_tool_state(server_key, "search", "allow", definition_hash="a" * 64)

    assert store.mark_config_changed(server_key, "search") is True
    before_bytes = path.read_bytes()
    before_mtime_ns = path.stat().st_mtime_ns

    assert store.mark_config_changed(server_key, "search") is False

    assert path.read_bytes() == before_bytes
    assert path.stat().st_mtime_ns == before_mtime_ns


def test_save_atomic_write_leaves_no_tmp_behind(tmp_path):
    path = tmp_path / "mcp_permissions.json"
    store = MCPPermissionStore(path)

    store.set_kill_switch(True)

    assert path.exists()
    assert not (tmp_path / "mcp_permissions.json.tmp").exists()
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert "updated_at" in on_disk
    assert on_disk["schema_version"] == 1


def test_store_states_and_default_global_constants():
    assert STORE_STATES == ("allow", "ask", "deny")
    assert DEFAULT_GLOBAL == "ask"
    assert SCHEMA_VERSION == 1


# -- Task 2: GatedToolRef + resolve_builtin_state -----------------------------

from tldw_chatbook.MCP.permission_store import (
    BUILTIN_TOOL_SERVER_KEY,
    GatedToolRef,
    HIGH_RISK_TAGS,
    resolve_builtin_state,
)

BUILTIN_KEY = "agent:builtin"


def _ref(name="calculator", tags=()):
    return GatedToolRef(
        server_key=BUILTIN_KEY,
        name=name,
        description="d",
        input_schema={"type": "object"},
        tags=tuple(tags),
    )


def _payload(*, global_default=None, server_default=None, tool_state=None):
    server: dict = {}
    if server_default is not None:
        server["default"] = server_default
    if tool_state is not None:
        server["tools"] = {"calculator": {"state": tool_state}}
    profile: dict = {"servers": {BUILTIN_KEY: server} if server else {}}
    if global_default is not None:
        profile["global_default"] = global_default
    return {"profiles": {"default": profile}}


def test_builtin_floor_is_allow_not_the_mcp_global_default():
    # MCP's global default is "ask"; built-ins must NOT inherit it, or
    # calculator would prompt on every use.
    eff = resolve_builtin_state(_payload(global_default="ask"), _ref())
    assert eff.state == "allow"
    assert eff.risk_floored is False


def test_empty_payload_resolves_to_allow_floor():
    eff = resolve_builtin_state({}, _ref())
    assert eff.state == "allow"


def test_high_risk_tag_floors_inherited_allow_to_ask():
    eff = resolve_builtin_state({}, _ref(tags=("mutates",)))
    assert eff.state == "ask"
    assert eff.risk_floored is True


def test_explicit_tool_override_allow_is_not_floored():
    eff = resolve_builtin_state(_payload(tool_state="allow"), _ref(tags=("mutates",)))
    assert eff.state == "allow"
    assert eff.origin == "tool_override"
    assert eff.risk_floored is False


def test_server_default_beats_the_builtin_floor():
    eff = resolve_builtin_state(_payload(server_default="deny"), _ref())
    assert eff.state == "deny"
    assert eff.origin == "server_default"


def test_no_hash_comparison_for_builtins():
    # An allow override with a STALE/absent definition_hash must stay
    # allow -- the rug-pull guard is deliberately not applied to
    # in-process code (it would re-prompt on every app upgrade).
    payload = _payload(tool_state="allow")
    entry = payload["profiles"]["default"]["servers"][BUILTIN_KEY]["tools"]
    entry["calculator"]["definition_hash"] = "stale-and-wrong"
    eff = resolve_builtin_state(payload, _ref())
    assert eff.state == "allow"
    assert eff.config_changed is False


def test_builtin_and_mcp_builtin_server_namespaces_are_disjoint():
    """A decision for the built-in MCP SERVER must not govern the
    agent-runtime tool of the same name, or vice versa."""
    from tldw_chatbook.MCP.readiness import BUILTIN_SERVER_KEY

    assert BUILTIN_SERVER_KEY != BUILTIN_TOOL_SERVER_KEY
    # A deny recorded against the MCP built-in server leaves the
    # agent-runtime tool of the same name on its own floor.
    payload = {
        "profiles": {
            "default": {
                "servers": {
                    BUILTIN_SERVER_KEY: {"tools": {"calculator": {"state": "deny"}}}
                }
            }
        }
    }
    assert resolve_builtin_state(payload, _ref("calculator")).state == "allow"


def test_mcp_resolver_is_unaffected_by_the_builtin_floor():
    # Guard the "do not modify resolve_effective_state" constraint: an
    # MCP tool with no entries still inherits the MCP global default.
    from tldw_chatbook.MCP.permission_store import resolve_effective_state
    from tldw_chatbook.MCP.hub_tool_catalog import HubTool

    tool = HubTool(
        server_key="local:x",
        server_label="x",
        source="local",
        name="t",
        description="d",
        input_schema=None,
        tags=(),
        stale=False,
        executable=True,
    )
    assert resolve_effective_state({}, tool).state == "ask"


# -- Task 1: HASH_FREE_SERVER_KEYS exemption ----------------------------------

from tldw_chatbook.MCP.permission_store import HASH_FREE_SERVER_KEYS


def test_hash_free_keys_contains_exactly_the_builtin_namespace():
    """Pin the CONTENTS. Adding a remote namespace here would silently
    disable the rug-pull guard for it -- the one way this change could
    become a real weakening.

    RAG-48 part 2: widened to also cover ``builtin:tldw_chatbook`` (the
    built-in MCP *server* namespace, see
    ``test_builtin_and_mcp_builtin_server_namespaces_are_disjoint`` above)
    -- it is, like ``agent:builtin``, in-process code shipped with the app,
    not a remote server, so the same "adding a remote namespace would be
    the real weakening" guarantee still holds with two members."""
    from tldw_chatbook.MCP.readiness import BUILTIN_SERVER_KEY

    assert HASH_FREE_SERVER_KEYS == frozenset(
        {BUILTIN_TOOL_SERVER_KEY, BUILTIN_SERVER_KEY}
    )


def test_builtin_server_is_hash_free():
    from tldw_chatbook.MCP.readiness import BUILTIN_SERVER_KEY

    assert BUILTIN_SERVER_KEY in HASH_FREE_SERVER_KEYS
    assert "builtin:tldw_chatbook" in HASH_FREE_SERVER_KEYS


def test_builtin_allow_survives_schema_change(tmp_path):
    """A schema arriving for a builtin MCP-hub tool that already has a
    stored 'allow' (granted back when input_schema was always None, per
    RAG-48 part 1) must not rug-pull-downgrade it to 'ask' -- that is the
    entire point of the builtin server namespace being hash-free. Mirrors
    test_resolve_effective_state_hash_mismatch_downgrades_allow_to_ask's
    (Tests/MCP/test_permission_resolution.py) arrange/act, flipping the
    expectation, but drives it through the real store (not a hand-built
    payload) to exercise the actual write path too.
    """
    from tldw_chatbook.MCP.hub_tool_catalog import HubTool
    from tldw_chatbook.MCP.permission_store import resolve_effective_state

    server_key = "builtin:tldw_chatbook"
    tool_name = "chat_with_llm"
    store = MCPPermissionStore(tmp_path / "mcp_permissions.json")
    # Hash-free namespace: no definition_hash kwarg needed or stored.
    store.set_tool_state(server_key, tool_name, "allow")
    entry = store.get_tool_entry(server_key, tool_name)
    assert entry["state"] == "allow"
    assert "definition_hash" not in entry
    store.read_snapshot_strict()

    def _tool(input_schema):
        return HubTool(
            server_key=server_key,
            server_label="tldw_chatbook",
            source="builtin",
            name=tool_name,
            description="Chat.",
            input_schema=input_schema,
            tags=(),
            stale=False,
            executable=True,
        )

    payload = store.load()

    before = resolve_effective_state(payload, _tool(None))
    assert before.state == "allow"
    assert before.config_changed is False

    # The schema now arrives (RAG-48 part 2's catalog flip) -- resolving
    # the SAME stored allow against a tool that now carries a real
    # inputSchema must not downgrade it.
    after = resolve_effective_state(
        payload,
        _tool({"type": "object", "properties": {"message": {"type": "string"}}}),
    )
    assert after.state == "allow"
    assert after.origin == "tool_override"
    assert after.config_changed is False


def test_builtin_allow_with_legacy_stored_hash_is_not_rug_pulled():
    """Real on-disk data: entries written under the OLD code (before this
    task shipped) carry a REAL definition_hash(description, None) -- prior
    to RAG-48 part 1, builtin tools' input_schema was always None, so that
    is exactly what unified_control_plane_service.py's set_tool_state()
    hashed and stored for every builtin "allow" a user had already granted.

    The hash-free skip in resolve_effective_state() must key off
    tool.server_key (HASH_FREE_SERVER_KEYS membership) -- NOT off whether
    the stored entry happens to carry a hash. An implementation that
    instead skipped the comparison only when `tool_entry.get(
    "definition_hash")` was falsy would pass
    test_builtin_allow_survives_schema_change (which arranges its stored
    entry via the new hash-free set_tool_state(), so definition_hash is
    always None there) while still rug-pulling every REAL upgraded user,
    whose stored entry carries a real legacy digest -- exactly the failure
    the ORDER constraint in the task brief exists to prevent.

    Arrange the payload directly (bypassing set_tool_state entirely) to
    reproduce the actual legacy on-disk shape, not the shape the new
    hash-free write path produces.
    """
    from tldw_chatbook.MCP.hub_tool_catalog import HubTool
    from tldw_chatbook.MCP.permission_store import (
        definition_hash,
        resolve_effective_state,
    )

    server_key = "builtin:tldw_chatbook"
    tool_name = "chat_with_llm"
    description = "Chat."
    legacy_hash = definition_hash(description, None)  # what the OLD code stored
    payload = {
        "schema_version": SCHEMA_VERSION,
        "kill_switch": False,
        "profiles": {
            "default": {
                "global_default": DEFAULT_GLOBAL,
                "servers": {
                    server_key: {
                        "tools": {
                            tool_name: {
                                "state": "allow",
                                "definition_hash": legacy_hash,
                            }
                        }
                    }
                },
            }
        },
    }
    tool = HubTool(
        server_key=server_key,
        server_label="tldw_chatbook",
        source="builtin",
        name=tool_name,
        description=description,
        # The schema has now arrived (RAG-48 part 2's catalog flip) -- this
        # does NOT match the None the legacy hash was computed against.
        input_schema={"type": "object", "properties": {"message": {"type": "string"}}},
        tags=(),
        stale=False,
        executable=True,
    )

    result = resolve_effective_state(payload, tool)

    assert result.state == "allow"
    assert result.origin == "tool_override"
    assert result.config_changed is False


def test_builtin_allow_with_legacy_config_changed_marker_is_ignored():
    """A persisted config_changed=True marker (e.g. set by a pre-fix
    resolve pass, or a hand-edited store) must also be ignored for
    hash-free server keys -- resolve_builtin_state's precedent
    (agent:builtin) never reads any hash/config_changed field at all for
    its namespace; resolve_effective_state's hash-free skip must match
    that for builtin:tldw_chatbook too. Neither the stale-hash branch nor
    the marked-changed branch of the rug-pull guard may fire for this
    namespace."""
    from tldw_chatbook.MCP.hub_tool_catalog import HubTool
    from tldw_chatbook.MCP.permission_store import resolve_effective_state

    server_key = "builtin:tldw_chatbook"
    tool_name = "chat_with_llm"
    payload = {
        "schema_version": SCHEMA_VERSION,
        "kill_switch": False,
        "profiles": {
            "default": {
                "global_default": DEFAULT_GLOBAL,
                "servers": {
                    server_key: {
                        "tools": {
                            tool_name: {
                                "state": "allow",
                                "definition_hash": "stale-and-wrong",
                                "config_changed": True,
                            }
                        }
                    }
                },
            }
        },
    }
    tool = HubTool(
        server_key=server_key,
        server_label="tldw_chatbook",
        source="builtin",
        name=tool_name,
        description="Chat.",
        input_schema={"type": "object"},
        tags=(),
        stale=False,
        executable=True,
    )

    result = resolve_effective_state(payload, tool)

    assert result.state == "allow"
    assert result.origin == "tool_override"
    assert result.config_changed is False


def test_allow_without_hash_is_permitted_for_the_builtin_namespace(tmp_path):
    store = MCPPermissionStore(tmp_path / "mcp_permissions.json")

    store.set_tool_state(BUILTIN_TOOL_SERVER_KEY, "write_thing", "allow")

    entry = store.get_tool_entry(BUILTIN_TOOL_SERVER_KEY, "write_thing")
    assert entry["state"] == "allow"
    assert not entry.get("definition_hash")


def test_allow_without_hash_still_raises_for_an_mcp_server(tmp_path):
    """MCP's guard is unchanged."""
    store = MCPPermissionStore(tmp_path / "mcp_permissions.json")

    with pytest.raises(ValueError, match="definition_hash"):
        store.set_tool_state("local:docs", "some_tool", "allow")


def test_deny_and_clear_need_no_hash_for_either_namespace(tmp_path):
    store = MCPPermissionStore(tmp_path / "mcp_permissions.json")

    store.set_tool_state(BUILTIN_TOOL_SERVER_KEY, "write_thing", "deny")
    store.set_tool_state("local:docs", "some_tool", "deny")
    store.set_tool_state(BUILTIN_TOOL_SERVER_KEY, "write_thing", None)

    assert store.get_tool_entry(BUILTIN_TOOL_SERVER_KEY, "write_thing") is None


# -- P2 Task 1: built-in-only risk vocabulary ---------------------------------

from tldw_chatbook.MCP.permission_store import BUILTIN_HIGH_RISK_TAGS


def test_builtin_risk_set_is_a_strict_superset_of_the_mcp_set():
    """Built-ins floor on everything MCP does, plus reads and network."""
    assert HIGH_RISK_TAGS < BUILTIN_HIGH_RISK_TAGS
    assert "reads" in BUILTIN_HIGH_RISK_TAGS
    assert "reads" not in HIGH_RISK_TAGS
    assert "network" in BUILTIN_HIGH_RISK_TAGS
    assert "network" not in HIGH_RISK_TAGS


def test_mcp_high_risk_set_is_unchanged():
    """Pin the CONTENTS: widening this set would make remote MCP tools
    carrying the new tag start prompting, which P2 must not cause."""
    assert HIGH_RISK_TAGS == frozenset({"mutates", "process"})


def test_reads_tag_floors_an_inherited_builtin_allow_to_ask():
    eff = resolve_builtin_state({}, _ref(name="read_file", tags=("reads",)))
    assert eff.state == "ask"
    assert eff.risk_floored is True


def test_reads_tag_does_not_floor_an_mcp_tool():
    """The asymmetry is deliberate: only resolve_builtin_state learned the
    new tag. An MCP tool inheriting `allow` keeps it despite the tag."""
    from tldw_chatbook.MCP.permission_store import resolve_effective_state
    from tldw_chatbook.MCP.hub_tool_catalog import HubTool

    tool = HubTool(
        server_key="local:x",
        server_label="x",
        source="local",
        name="t",
        description="d",
        input_schema=None,
        tags=("reads",),
        stale=False,
        executable=True,
    )
    eff = resolve_effective_state(_payload(global_default="allow"), tool)
    assert eff.state == "allow"
    assert eff.risk_floored is False


def test_mutates_still_floors_an_mcp_tool():
    """Negative control for the test above: MCP's own flooring still works,
    so a passing `test_reads_tag_does_not_floor_an_mcp_tool` proves the tag
    was not added to HIGH_RISK_TAGS -- not merely that flooring is broken."""
    from tldw_chatbook.MCP.permission_store import resolve_effective_state
    from tldw_chatbook.MCP.hub_tool_catalog import HubTool

    tool = HubTool(
        server_key="local:x",
        server_label="x",
        source="local",
        name="t",
        description="d",
        input_schema=None,
        tags=("mutates",),
        stale=False,
        executable=True,
    )
    eff = resolve_effective_state(_payload(global_default="allow"), tool)
    assert eff.state == "ask"
    assert eff.risk_floored is True


def test_explicit_builtin_tool_override_beats_the_reads_floor():
    """An explicit user choice is still not floored -- same rule the
    `mutates` path already follows."""
    eff = resolve_builtin_state(_payload(tool_state="allow"), _ref(tags=("reads",)))
    assert eff.state == "allow"
    assert eff.origin == "tool_override"
    assert eff.risk_floored is False


# -- Task 5 (workspace-assistant-defaults): named permission profiles -----------

from tldw_chatbook.MCP.permission_store import resolve_effective_state_by_key

#: Server key for the named-profile resolver tests. Deliberately the one
#: ``BY_KEY_HASH_FREE_SERVER_KEYS`` member ("builtin:tldw_chatbook"):
#: ``resolve_effective_state_by_key`` collapses any other key's "allow" to
#: "ask" (no live HubTool to verify the grant against), which would make
#: the "allow survives in the default profile" assertion below test the
#: collapse instead of the cross-profile inheritance. It is also in
#: ``HASH_FREE_SERVER_KEYS``, so ``set_tool_state(..., "allow")`` needs no
#: definition_hash for it ("local:__local__" is in neither set, which is
#: why the brief directs the adaptation).
PROFILE_TEST_SERVER_KEY = "builtin:tldw_chatbook"


@pytest.fixture()
def store(tmp_path):
    """A fresh permission store on a per-test file, matching this file's
    construct-per-test tmp_path style."""
    return MCPPermissionStore(tmp_path / "mcp_permissions.json")


def test_named_profile_survives_load_and_normalizes(store, tmp_path):
    store.ensure_profile("ws-w-1")
    store.save({**store.load()})
    reloaded = MCPPermissionStore(tmp_path / "mcp_permissions.json").load()
    assert "ws-w-1" in reloaded["profiles"]
    # hand-edited named profile with null servers coerces on load
    payload = reloaded
    payload["profiles"]["ws-w-1"]["servers"] = None
    store.save(payload)
    assert isinstance(store.load()["profiles"]["ws-w-1"]["servers"], dict)


def test_mutators_write_only_the_named_profile(store):
    store.ensure_profile("ws-w-1")
    store.set_tool_state("local:__local__", "fs_write", "deny", profile_id="ws-w-1")
    payload = store.load()
    named = payload["profiles"]["ws-w-1"]["servers"]["local:__local__"]["tools"][
        "fs_write"
    ]
    assert named["state"] == "deny"
    assert "local:__local__" not in payload["profiles"]["default"]["servers"]


def test_resolver_inherits_level_by_level(store):
    store.set_tool_state(
        PROFILE_TEST_SERVER_KEY, "fs_read", "allow", definition_hash=None
    )
    store.set_server_default(PROFILE_TEST_SERVER_KEY, "ask", profile_id="ws-w-1")
    payload = store.load()
    # named server default beats default-profile tool override (per-level chain)
    state = resolve_effective_state_by_key(
        payload, PROFILE_TEST_SERVER_KEY, "fs_read", profile_id="ws-w-1"
    )
    assert state.state == "ask"
    # key absent from named falls through to default-profile tool override
    state = resolve_effective_state_by_key(payload, PROFILE_TEST_SERVER_KEY, "fs_read")
    assert state.state == "allow"


def test_unknown_profile_id_inherits_everything(store):
    payload = store.load()
    state = resolve_effective_state_by_key(
        payload, "local:__local__", "fs_read", profile_id="ws-never-created"
    )
    assert state.state == DEFAULT_GLOBAL  # fresh workspace behaves like today


# --- TASK-26012: per-argument allow rules -----------------------------------


def _rule_tool(server_key="srv", name="search", *, tags=(), schema=None):
    from tldw_chatbook.MCP.hub_tool_catalog import HubTool

    return HubTool(
        server_key=server_key,
        server_label="Server",
        source="mcp",
        name=name,
        description="A tool.",
        input_schema=schema or {"type": "object"},
        tags=tuple(tags),
        stale=False,
        executable=True,
    )


def test_arg_rule_allows_exact_args_and_still_prompts_otherwise(tmp_path) -> None:
    """AC#1/#2: the rule quiets exactly the saved argument shape."""
    from tldw_chatbook.MCP.permission_store import (
        MCPPermissionStore,
        arg_rule_allows,
    )

    store = MCPPermissionStore(tmp_path / "perm.json")
    tool = _rule_tool()
    store.add_tool_arg_rule(
        "srv",
        "search",
        args={"query": "site status", "limit": 5},
        definition_hash=definition_hash(tool.description, tool.input_schema),
    )

    payload = store.load()
    assert arg_rule_allows(payload, tool, {"query": "site status", "limit": 5})
    assert arg_rule_allows(payload, tool, {"limit": 5, "query": "site status"}), (
        "argument order must not matter"
    )
    assert not arg_rule_allows(payload, tool, {"query": "DIFFERENT", "limit": 5})
    assert not arg_rule_allows(payload, tool, {"query": "site status"})


def test_arg_rule_field_glob_patterns_match_one_field(tmp_path) -> None:
    """AC#1: hand-written field/pattern rules give hermes-style globs."""
    from tldw_chatbook.MCP.permission_store import (
        MCPPermissionStore,
        arg_rule_allows,
    )

    store = MCPPermissionStore(tmp_path / "perm.json")
    tool = _rule_tool()
    payload = store.load()
    profile = payload["profiles"]["default"]
    entry = (
        profile.setdefault("servers", {})
        .setdefault("srv", {})
        .setdefault("tools", {})
        .setdefault("search", {})
    )
    entry["arg_rules"] = [
        {
            "field": "query",
            "pattern": "docs *",
            "definition_hash": definition_hash(tool.description, tool.input_schema),
        }
    ]

    assert arg_rule_allows(payload, tool, {"query": "docs search syntax"})
    assert not arg_rule_allows(payload, tool, {"query": "rm everything"})


def test_arg_rules_participate_in_the_rug_pull_guard(tmp_path) -> None:
    """AC#4: a changed tool definition makes the rule inert."""
    from tldw_chatbook.MCP.permission_store import (
        MCPPermissionStore,
        arg_rule_allows,
    )

    store = MCPPermissionStore(tmp_path / "perm.json")
    tool = _rule_tool()
    store.add_tool_arg_rule(
        "srv",
        "search",
        args={"query": "x"},
        definition_hash=definition_hash(tool.description, tool.input_schema),
    )
    changed = _rule_tool(schema={"type": "object", "properties": {"q": {}}})

    payload = store.load()
    assert arg_rule_allows(payload, tool, {"query": "x"})
    assert not arg_rule_allows(payload, changed, {"query": "x"})


def test_arg_rules_never_quiet_high_risk_tools(tmp_path) -> None:
    """AC#5: the risk floor beats any argument rule."""
    from tldw_chatbook.MCP.permission_store import (
        MCPPermissionStore,
        arg_rule_allows,
    )

    store = MCPPermissionStore(tmp_path / "perm.json")
    risky = _rule_tool(tags=("mutates",))
    store.add_tool_arg_rule(
        "srv",
        "search",
        args={"query": "x"},
        definition_hash=definition_hash(risky.description, risky.input_schema),
    )

    assert not arg_rule_allows(store.load(), risky, {"query": "x"})


def test_service_arg_rule_round_trip(tmp_path) -> None:
    """The service passthrough hashes the live tool and the matcher agrees."""
    from tldw_chatbook.MCP.unified_control_plane_service import (
        UnifiedMCPControlPlaneService,
    )

    service = UnifiedMCPControlPlaneService.__new__(UnifiedMCPControlPlaneService)
    service._permission_store = MCPPermissionStore(tmp_path / "perm.json")
    tool = _rule_tool()

    service.add_tool_arg_rule("srv", "search", args={"query": "x"}, tool=tool)

    assert service.arg_rule_allows_call(tool, {"query": "x"}) is True
    assert service.arg_rule_allows_call(tool, {"query": "y"}) is False


# --- task-32281: list/remove exact-input allow rules ------------------------


def test_list_tool_arg_rules_returns_rule_id_and_created_at(tmp_path) -> None:
    """AC#1: the inspector needs a rule_id to remove BY and text to show."""
    from tldw_chatbook.MCP.permission_store import MCPPermissionStore

    store = MCPPermissionStore(tmp_path / "perm.json")
    tool = _rule_tool()
    store.add_tool_arg_rule(
        "srv",
        "search",
        args={"query": "x"},
        definition_hash=definition_hash(tool.description, tool.input_schema),
    )

    rules = store.list_tool_arg_rules("srv", "search")

    assert len(rules) == 1
    assert rules[0]["rule_id"] == rules[0]["args_json"]
    assert json.loads(rules[0]["args_json"]) == {"query": "x"}
    assert rules[0]["created_at"]


def test_list_tool_arg_rules_omits_hand_written_field_pattern_rules(tmp_path) -> None:
    """Only the exact-input shape the card writes is "a rule" here -- a
    hand-written glob rule has no `args_json` and isn't this surface's
    concern (it's still honored by `arg_rule_allows`, just not listed)."""
    from tldw_chatbook.MCP.permission_store import MCPPermissionStore

    store = MCPPermissionStore(tmp_path / "perm.json")
    tool = _rule_tool()
    payload = store.load()
    entry = (
        payload["profiles"]["default"]
        .setdefault("servers", {})
        .setdefault("srv", {})
        .setdefault("tools", {})
        .setdefault("search", {})
    )
    entry["arg_rules"] = [
        {
            "field": "query",
            "pattern": "docs *",
            "definition_hash": definition_hash(tool.description, tool.input_schema),
        }
    ]
    store.save(payload)

    assert store.list_tool_arg_rules("srv", "search") == []


def test_list_tool_arg_rules_empty_for_unknown_tool(tmp_path) -> None:
    from tldw_chatbook.MCP.permission_store import MCPPermissionStore

    store = MCPPermissionStore(tmp_path / "perm.json")

    assert store.list_tool_arg_rules("srv", "search") == []


def test_remove_tool_arg_rule_round_trip_makes_the_next_call_ask_again(
    tmp_path,
) -> None:
    """AC#1: removing a rule makes the next identical call ask again."""
    from tldw_chatbook.MCP.permission_store import (
        MCPPermissionStore,
        arg_rule_allows,
    )

    store = MCPPermissionStore(tmp_path / "perm.json")
    tool = _rule_tool()
    store.add_tool_arg_rule(
        "srv",
        "search",
        args={"query": "x"},
        definition_hash=definition_hash(tool.description, tool.input_schema),
    )
    rule_id = store.list_tool_arg_rules("srv", "search")[0]["rule_id"]
    assert arg_rule_allows(store.load(), tool, {"query": "x"})

    removed = store.remove_tool_arg_rule("srv", "search", rule_id)

    assert removed is True
    assert store.list_tool_arg_rules("srv", "search") == []
    assert not arg_rule_allows(store.load(), tool, {"query": "x"})


def test_removing_the_last_rule_of_a_state_less_tool_stays_strictly_valid(
    tmp_path,
) -> None:
    """Review round 1 (Critical): a tool that only ever had `arg_rules`
    (no whole-tool `state`) used to leave `{}` behind when its last rule
    was removed -- `_validate_strict_profile()` rejects a tool entry with
    neither key, invalidating the WHOLE profile for `read_snapshot_
    strict()`/`read_profile_inventory_snapshot()` callers (the
    Permissions-mode profile selector)."""
    store = MCPPermissionStore(tmp_path / "perm.json")
    tool = _rule_tool()
    store.add_tool_arg_rule(
        "srv",
        "search",
        args={"query": "x"},
        definition_hash=definition_hash(tool.description, tool.input_schema),
    )
    rule_id = store.list_tool_arg_rules("srv", "search")[0]["rule_id"]

    assert store.remove_tool_arg_rule("srv", "search", rule_id) is True

    # The empty tool entry itself is gone -- not left behind as `{}`.
    server_entry = store.load()["profiles"]["default"]["servers"].get("srv", {})
    assert "search" not in server_entry.get("tools", {})
    # Both strict-read seams still validate the store.
    strict = store.read_snapshot_strict()
    inventory = store.read_profile_inventory_snapshot()
    assert inventory.payload == strict.payload


def test_remove_tool_arg_rule_unknown_id_is_a_no_op(tmp_path) -> None:
    from tldw_chatbook.MCP.permission_store import MCPPermissionStore

    store = MCPPermissionStore(tmp_path / "perm.json")
    tool = _rule_tool()
    store.add_tool_arg_rule(
        "srv",
        "search",
        args={"query": "x"},
        definition_hash=definition_hash(tool.description, tool.input_schema),
    )

    assert store.remove_tool_arg_rule("srv", "search", "not-a-real-rule-id") is False
    assert len(store.list_tool_arg_rules("srv", "search")) == 1


def test_remove_tool_arg_rule_only_deletes_the_matching_rule(tmp_path) -> None:
    from tldw_chatbook.MCP.permission_store import MCPPermissionStore

    store = MCPPermissionStore(tmp_path / "perm.json")
    tool = _rule_tool()
    store.add_tool_arg_rule(
        "srv",
        "search",
        args={"query": "x"},
        definition_hash=definition_hash(tool.description, tool.input_schema),
    )
    store.add_tool_arg_rule(
        "srv",
        "search",
        args={"query": "y"},
        definition_hash=definition_hash(tool.description, tool.input_schema),
    )
    rules = store.list_tool_arg_rules("srv", "search")
    keep_id = next(
        r["rule_id"] for r in rules if json.loads(r["args_json"])["query"] == "y"
    )
    remove_id = next(
        r["rule_id"] for r in rules if json.loads(r["args_json"])["query"] == "x"
    )

    assert store.remove_tool_arg_rule("srv", "search", remove_id) is True

    remaining = store.list_tool_arg_rules("srv", "search")
    assert [r["rule_id"] for r in remaining] == [keep_id]


def test_service_list_and_remove_tool_arg_rules_round_trip(tmp_path) -> None:
    """The service mirrors the store's two new methods (task-32281)."""
    from tldw_chatbook.MCP.unified_control_plane_service import (
        UnifiedMCPControlPlaneService,
    )

    service = UnifiedMCPControlPlaneService.__new__(UnifiedMCPControlPlaneService)
    service._permission_store = MCPPermissionStore(tmp_path / "perm.json")
    tool = _rule_tool()
    service.add_tool_arg_rule("srv", "search", args={"query": "x"}, tool=tool)

    rules = service.list_tool_arg_rules("srv", "search")
    assert len(rules) == 1

    removed = service.remove_tool_arg_rule("srv", "search", rules[0]["rule_id"])

    assert removed is True
    assert service.list_tool_arg_rules("srv", "search") == []
    assert service.arg_rule_allows_call(tool, {"query": "x"}) is False


def test_strict_snapshot_accepts_an_arg_rule_only_tool_entry(tmp_path) -> None:
    """Regression (task-32281): `add_tool_arg_rule()` (task-26012) has
    always written a tool entry with `arg_rules` but no `state` -- before
    this fix, `read_snapshot_strict()`/`read_profile_inventory_snapshot()`
    (the Permissions-mode profile-selector's own authority read) rejected
    the WHOLE profile as `invalid_shape` the moment any tool had ONLY an
    exact-input rule and no whole-tool override, which would have silently
    broken every such profile in production."""
    store = MCPPermissionStore(tmp_path / "perm.json")
    tool = _rule_tool()
    store.add_tool_arg_rule(
        "srv",
        "search",
        args={"query": "x"},
        definition_hash=definition_hash(tool.description, tool.input_schema),
    )

    strict = store.read_snapshot_strict()
    inventory = store.read_profile_inventory_snapshot()

    tool_entry = strict.payload["profiles"]["default"]["servers"]["srv"]["tools"][
        "search"
    ]
    assert "state" not in tool_entry
    assert len(tool_entry["arg_rules"]) == 1
    assert inventory.payload == strict.payload


def test_strict_snapshot_still_rejects_an_empty_tool_entry(tmp_path) -> None:
    """A tool entry with neither `state` nor `arg_rules` stays invalid --
    the fix widens what's ACCEPTED, not a blanket "any junk key is fine"."""
    store = MCPPermissionStore(tmp_path / "perm.json")
    payload = store.load()
    (
        payload["profiles"]["default"]
        .setdefault("servers", {})
        .setdefault("srv", {})
        .setdefault("tools", {})["search"]
    ) = {}
    store.save(payload)

    with pytest.raises(PermissionStoreSnapshotError, match="invalid_shape"):
        store.read_snapshot_strict()


def test_strict_snapshot_rejects_a_non_list_arg_rules_value(tmp_path) -> None:
    store = MCPPermissionStore(tmp_path / "perm.json")
    payload = store.load()
    (
        payload["profiles"]["default"]
        .setdefault("servers", {})
        .setdefault("srv", {})
        .setdefault("tools", {})["search"]
    ) = {"arg_rules": "not-a-list"}
    store.save(payload)

    with pytest.raises(PermissionStoreSnapshotError, match="invalid_shape"):
        store.read_snapshot_strict()


# --- task-32281 (Qodo #2597 #1 / #2600 #13): inheritance + mutation fence ---


def test_list_tool_arg_rules_lists_an_inherited_rule_with_its_owner(
    tmp_path,
) -> None:
    """Qodo #2597 #1 (High/Security): `arg_rule_allows` walks the profile
    CHAIN, so a rule stored on `default` keeps quieting calls made under a
    child profile. Listing read the selected profile ONLY, so the inspector
    showed no rule and no Remove control for a rule that was live -- the
    user could neither see nor revoke it.
    """
    from tldw_chatbook.MCP.permission_store import (
        MCPPermissionStore,
        arg_rule_allows,
    )

    store = MCPPermissionStore(tmp_path / "perm.json")
    tool = _rule_tool()
    store.ensure_profile("child")
    store.add_tool_arg_rule(
        "srv",
        "search",
        args={"query": "x"},
        definition_hash=definition_hash(tool.description, tool.input_schema),
    )

    # The rule really is in force under the child profile.
    assert arg_rule_allows(store.load(), tool, {"query": "x"}, profile_id="child")

    rules = store.list_tool_arg_rules("srv", "search", profile_id="child")

    assert len(rules) == 1
    assert rules[0]["profile_id"] == "default"
    assert json.loads(rules[0]["args_json"]) == {"query": "x"}
    # A rule stored in the reviewed profile names that profile, not an ancestor.
    assert store.list_tool_arg_rules("srv", "search")[0]["profile_id"] == "default"


def test_removing_an_inherited_rule_targets_its_owning_profile(tmp_path) -> None:
    """Qodo #2597 #1: Remove must delete where the rule LIVES. Aimed at the
    child (the profile being reviewed) it was a silent no-op and the rule
    kept authorizing calls."""
    from tldw_chatbook.MCP.permission_store import (
        MCPPermissionStore,
        arg_rule_allows,
    )

    store = MCPPermissionStore(tmp_path / "perm.json")
    tool = _rule_tool()
    store.ensure_profile("child")
    store.add_tool_arg_rule(
        "srv",
        "search",
        args={"query": "x"},
        definition_hash=definition_hash(tool.description, tool.input_schema),
    )
    rule = store.list_tool_arg_rules("srv", "search", profile_id="child")[0]

    # Aiming at the reviewed profile changes nothing (the pre-fix behaviour).
    assert (
        store.remove_tool_arg_rule("srv", "search", rule["rule_id"], profile_id="child")
        is False
    )
    assert arg_rule_allows(store.load(), tool, {"query": "x"}, profile_id="child")

    # Aiming at the OWNER -- what the UI now passes -- actually revokes it.
    assert (
        store.remove_tool_arg_rule(
            "srv", "search", rule["rule_id"], profile_id=rule["profile_id"]
        )
        is True
    )
    assert store.list_tool_arg_rules("srv", "search", profile_id="child") == []
    assert not arg_rule_allows(store.load(), tool, {"query": "x"}, profile_id="child")


def test_a_child_profiles_own_rules_shadow_the_defaults(tmp_path) -> None:
    """The listing stops at the first chain profile carrying rules, exactly
    like `arg_rule_allows`' own `return False` after that profile -- listing
    an ancestor's rules below a child's would advertise rules that cannot
    fire."""
    from tldw_chatbook.MCP.permission_store import (
        MCPPermissionStore,
        arg_rule_allows,
    )

    store = MCPPermissionStore(tmp_path / "perm.json")
    tool = _rule_tool()
    rule_hash = definition_hash(tool.description, tool.input_schema)
    store.ensure_profile("child")
    store.add_tool_arg_rule(
        "srv", "search", args={"query": "inherited"}, definition_hash=rule_hash
    )
    store.add_tool_arg_rule(
        "srv",
        "search",
        args={"query": "own"},
        definition_hash=rule_hash,
        profile_id="child",
    )

    rules = store.list_tool_arg_rules("srv", "search", profile_id="child")

    assert [r["profile_id"] for r in rules] == ["child"]
    assert json.loads(rules[0]["args_json"]) == {"query": "own"}
    # The resolver agrees: the shadowed default rule no longer authorizes.
    assert arg_rule_allows(store.load(), tool, {"query": "own"}, profile_id="child")
    assert not arg_rule_allows(
        store.load(), tool, {"query": "inherited"}, profile_id="child"
    )


def test_arg_rule_writes_route_through_the_guarded_mutation_path(tmp_path) -> None:
    """Qodo #2600 #13: `remove_tool_arg_rule` (and `add_tool_arg_rule`) did
    their own bare `load()` / mutate / `save()`, so a permission write
    landing between the load and the save was silently overwritten. Both now
    go through `_mutate_profile_locked` -- the SAME guarded path
    `set_tool_state` uses, which holds the resolved-path fence across the
    whole read-modify-write.
    """
    from tldw_chatbook.MCP.permission_store import MCPPermissionStore

    store = MCPPermissionStore(tmp_path / "perm.json")
    tool = _rule_tool()
    rule_hash = definition_hash(tool.description, tool.input_schema)
    guarded: list[str] = []
    original = store._mutate_profile_locked

    def _spy(profile_id, change, **kwargs):
        guarded.append(profile_id)
        return original(profile_id, change, **kwargs)

    store._mutate_profile_locked = _spy

    store.add_tool_arg_rule(
        "srv", "search", args={"query": "x"}, definition_hash=rule_hash
    )
    rule_id = store.list_tool_arg_rules("srv", "search")[0]["rule_id"]
    assert store.remove_tool_arg_rule("srv", "search", rule_id) is True

    assert guarded == ["default", "default"]


def test_concurrent_permission_writes_survive_arg_rule_churn(tmp_path) -> None:
    """Qodo #2600 #13, behaviourally: a `set_tool_state` write must never be
    lost to an arg-rule add/remove running beside it. Every state write below
    is to its OWN tool name, so the only way one can go missing is a stale
    payload being saved over it -- exactly the lost update the unfenced
    read-modify-write allowed.
    """
    from tldw_chatbook.MCP.permission_store import MCPPermissionStore
    import threading

    store = MCPPermissionStore(tmp_path / "perm.json")
    tool = _rule_tool()
    rule_hash = definition_hash(tool.description, tool.input_schema)
    writes = 60
    errors: list[BaseException] = []

    def _set_states() -> None:
        try:
            for index in range(writes):
                store.set_tool_state("srv", f"tool-{index}", "deny")
        except BaseException as exc:  # noqa: BLE001 -- reported to the test
            errors.append(exc)

    def _churn_rules() -> None:
        try:
            for index in range(writes):
                store.add_tool_arg_rule(
                    "srv",
                    "search",
                    args={"query": f"q{index}"},
                    definition_hash=rule_hash,
                )
                rules = store.list_tool_arg_rules("srv", "search")
                store.remove_tool_arg_rule("srv", "search", rules[0]["rule_id"])
        except BaseException as exc:  # noqa: BLE001 -- reported to the test
            errors.append(exc)

    threads = [
        threading.Thread(target=_set_states),
        threading.Thread(target=_churn_rules),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)

    assert not errors, errors
    tools = store.load()["profiles"]["default"]["servers"]["srv"]["tools"]
    missing = [f"tool-{i}" for i in range(writes) if f"tool-{i}" not in tools]
    assert missing == [], f"permission writes lost to arg-rule churn: {missing}"


def test_add_tool_arg_rule_still_seeds_a_missing_named_profile(tmp_path) -> None:
    """Qodo #2600 #13 fix dropped `add_tool_arg_rule`'s separate
    `ensure_profile()` round trip -- `_mutate_profile_locked` seeds the
    profile inside the fence instead, which must keep working."""
    from tldw_chatbook.MCP.permission_store import MCPPermissionStore

    store = MCPPermissionStore(tmp_path / "perm.json")
    tool = _rule_tool()
    store.add_tool_arg_rule(
        "srv",
        "search",
        args={"query": "x"},
        definition_hash=definition_hash(tool.description, tool.input_schema),
        profile_id="fresh",
    )

    rules = store.list_tool_arg_rules("srv", "search", profile_id="fresh")
    assert [r["profile_id"] for r in rules] == ["fresh"]
    assert "fresh" in store.load()["profiles"]


def test_load_backs_up_duplicate_key_json_and_returns_fresh_default(tmp_path):
    """task-32805.5: a duplicate key in an OTHERWISE-VALID policy file is an
    ambiguous (possibly tampered) input on a security boundary. The enforcement
    read must reject it and fall back to the fail-closed defaults, not silently
    take last-wins. The file is valid apart from the duplicate, so a backup can
    only mean the duplicate key itself was rejected.
    """
    valid = json.dumps(_fresh_payload_shape())
    # Inject a duplicate "kill_switch" whose last-wins value (true) would be
    # observable if the duplicate were accepted.
    dup = valid.replace(
        '"kill_switch": false', '"kill_switch": false, "kill_switch": true', 1
    )
    assert dup != valid  # sanity: the injection took
    path = tmp_path / "mcp_permissions.json"
    path.write_text(dup, encoding="utf-8")

    store = MCPPermissionStore(path)
    payload = store.load()

    assert payload == _fresh_payload_shape()  # fail-closed defaults, kill_switch False
    backup_path = tmp_path / "mcp_permissions.json.bak"
    assert backup_path.exists()
    assert backup_path.read_text(encoding="utf-8") == dup
    assert not path.exists()


def test_raw_getters_reject_duplicate_key_store_without_backup(tmp_path):
    """The best-effort inspection view must not present the last-wins reading
    of a duplicate-keyed policy file either; it returns defaults and, being
    read-only, never backs up or rewrites the file (task-32805.5)."""
    valid = json.dumps(_fresh_payload_shape())
    dup = valid.replace(
        '"global_default": "%s"' % DEFAULT_GLOBAL,
        '"global_default": "%s", "global_default": "allow"' % DEFAULT_GLOBAL,
        1,
    )
    assert dup != valid
    path = tmp_path / "mcp_permissions.json"
    path.write_text(dup, encoding="utf-8")
    store = MCPPermissionStore(path)

    # last-wins would have surfaced "allow"; the duplicate is rejected → default
    assert store.get_global_default() == DEFAULT_GLOBAL
    assert path.read_text(encoding="utf-8") == dup
    assert not path.with_suffix(".json.bak").exists()


def test_dismiss_suggestion_persists_tool_id_and_timestamp(tmp_path):
    """TASK-18928: a dismissed suggestion is remembered by its stable
    tool id and survives a store reload (not re-proposed)."""
    store = MCPPermissionStore(tmp_path / "mcp_permissions.json")

    store.dismiss_suggestion("local:docs", "search")

    dismissals = store.list_suggestion_dismissals()
    assert list(dismissals) == ["local:docs::search"]
    assert isinstance(dismissals["local:docs::search"], str)
    assert dismissals["local:docs::search"]

    reloaded = MCPPermissionStore(tmp_path / "mcp_permissions.json")
    assert reloaded.list_suggestion_dismissals() == dismissals

    payload = json.loads((tmp_path / "mcp_permissions.json").read_text())
    assert payload["suggestion_dismissals"] == dismissals


def test_restore_and_clear_suggestion_dismissals(tmp_path):
    store = MCPPermissionStore(tmp_path / "mcp_permissions.json")
    store.dismiss_suggestion("local:docs", "search")
    store.dismiss_suggestion("local:docs", "purge")

    store.restore_suggestion("local:docs", "search")

    assert list(store.list_suggestion_dismissals()) == ["local:docs::purge"]

    store.clear_suggestion_dismissals()

    assert store.list_suggestion_dismissals() == {}
    payload = json.loads((tmp_path / "mcp_permissions.json").read_text())
    # An empty dismissal set omits the key entirely (optional, like
    # ``updated_at``), keeping hand-diffable files unchanged when unused.
    assert "suggestion_dismissals" not in payload


def test_dismissing_never_touches_permission_policy(tmp_path):
    """Suggestions bookkeeping must not move standing policy (TASK-18928:
    nothing about suggestions changes runtime approval behavior)."""
    store = MCPPermissionStore(tmp_path / "mcp_permissions.json")
    before = store.load()

    store.dismiss_suggestion("local:docs", "search")

    after = store.load()
    assert after["profiles"] == before["profiles"]
    assert after["kill_switch"] == before["kill_switch"]


def test_load_coerces_invalid_suggestion_dismissals_without_resetting_policy(
    tmp_path,
):
    """A hand-corrupted dismissal map is nuisance data, not policy: it is
    dropped in place (the profiles coercion precedent) instead of
    triggering the backup-and-reset corruption path."""
    path = tmp_path / "mcp_permissions.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "kill_switch": False,
                "profiles": {
                    "default": {
                        "global_default": "ask",
                        "servers": {
                            "local:docs": {
                                "default": "ask",
                                "tools": {"search": {"state": "deny"}},
                            }
                        },
                    }
                },
                "suggestion_dismissals": {"local:docs::search": 5},
            }
        )
    )

    store = MCPPermissionStore(path)
    payload = store.load()

    assert payload["profiles"]["default"]["servers"]["local:docs"]["tools"][
        "search"
    ] == {"state": "deny"}
    assert store.list_suggestion_dismissals() == {}
