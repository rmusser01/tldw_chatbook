"""Behavioral recovery evidence for installed operational owners."""

import errno
import os
from pathlib import Path
import subprocess
import sys

import pytest


def test_sync_capture_policy_keeps_runtime_authority_inactive():
    from tldw_chatbook.Sync_Interop.recovery import recovery_adapters

    adapters = recovery_adapters()
    assert adapters
    assert all(adapter.activation_required for adapter in adapters)


@pytest.mark.parametrize(
    "package",
    [
        "Sync_Interop",
        "Notifications",
        "Workspaces",
        "Subscriptions",
        "Calendar_Interop",
        "Kanban_Interop",
        "Widgets.Tamagotchi",
        "Scheduling",
        "Notes",
        "Agents",
        "MCP",
        "runtime_policy",
    ],
)
def test_recovery_import_is_declaration_only(package, tmp_path):
    code = f"""import importlib, sys
importlib.import_module("tldw_chatbook.{package}.recovery")
assert "tldw_chatbook.config" not in sys.modules, "recovery imported configuration bootstrap"
assert not any(k.endswith((".server_sync_service", ".notification_dispatch_service", ".registry_service", ".base_tamagotchi")) for k in sys.modules), "recovery imported runtime services"
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=Path(__file__).resolve().parents[2],
        env=dict(os.environ),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


from contextlib import closing
from dataclasses import replace
import importlib
import json
import sqlite3
from threading import Event

from Tests.Backup_Recovery.test_core_owners import application_authority
from tldw_chatbook.Backup_Recovery.models import (
    DiscoveryContext,
    DISCOVERY_CONTEXT_KEY,
    StorageItem,
)

# Actual installed constructors, not hand-built schema/version labels.
STORES = {
    "calendar": (
        "Calendar_Interop.local_calendar_db",
        "LocalCalendarDB",
        "Calendar_Interop.recovery",
        "calendar.local",
        None,
    ),
    "kanban": (
        "Kanban_Interop.local_kanban_service",
        "LocalKanbanService",
        "Kanban_Interop.recovery",
        "kanban.local",
        None,
    ),
    "workspaces": (
        "DB.Workspace_DB",
        "WorkspaceDB",
        "DB.recovery_operations",
        "db.workspaces",
        "workspaces_db_path",
    ),
    "agent_runs": (
        "DB.AgentRuns_DB",
        "AgentRunsDB",
        "DB.recovery_operations",
        "db.agent_runs",
        None,
    ),
    "subscriptions": (
        "DB.Subscriptions_DB",
        "SubscriptionsDB",
        "DB.recovery_operations",
        "db.subscriptions",
        "subscriptions_db_path",
    ),
    "scheduled_tasks": (
        "Scheduling.db.scheduled_tasks_db",
        "ScheduledTasksDB",
        "Scheduling.recovery",
        "db.scheduled_tasks",
        "scheduled_tasks_db_path",
    ),
    "notifications": (
        "Notifications.client_notifications_db",
        "ClientNotificationsDB",
        "Notifications.recovery",
        "notifications.client",
        "notifications_db_path",
    ),
    "events": (
        "Notifications.event_state_repository",
        "EventStateRepository",
        "Notifications.recovery",
        "runtime.event_state",
        None,
    ),
    "sync": (
        "Sync_Interop.sync_state_repository",
        "SyncStateRepository",
        "Sync_Interop.recovery",
        "runtime.sync_state",
        None,
    ),
    "file_notes": (
        "Notes.file_notes_replica",
        "FileNotesReplica",
        "Notes.recovery",
        "notes.file_notes",
        None,
    ),
}


def operational_adapter(name):
    row = STORES[name]
    return next(
        a
        for a in importlib.import_module("tldw_chatbook." + row[2]).recovery_adapters()
        if a.owner_id == row[3]
    )


@pytest.fixture(params=tuple(STORES))
def operational_store(request, tmp_path):
    name = request.param
    module, symbol, *_ = STORES[name]
    source = tmp_path / (name + ".db")
    constructor = getattr(importlib.import_module("tldw_chatbook." + module), symbol)
    if name == "agent_runs":
        from Tests.agent_runs_owner import owned_agent_runs_db

        constructor = owned_agent_runs_db
    store = constructor(db_path=source) if name == "kanban" else constructor(source)
    if name in {"kanban", "notifications", "events", "sync"}:
        # These installed owners now defer their actual schema until first use.
        store._ensure_schema()
    try:
        yield name, source, store
    finally:
        if hasattr(store, "close"):
            store.close()


def test_operational_schema_matches_actual_constructor(operational_store):
    name, source, store = operational_store
    with closing(sqlite3.connect(source)) as conn:
        schema = tuple(
            row[0]
            for row in conn.execute(
                "SELECT sql FROM sqlite_schema WHERE sql IS NOT NULL ORDER BY type,name"
            )
        )
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        if conn.execute(
            "SELECT 1 FROM sqlite_schema WHERE name='schema_version'"
        ).fetchone():
            version = conn.execute(
                "SELECT MAX(version) FROM schema_version"
            ).fetchone()[0]
    if name == "kanban":
        with closing(sqlite3.connect(source)) as conn:
            version = int(
                conn.execute(
                    "SELECT value FROM local_kanban_schema_meta WHERE key='schema_version'"
                ).fetchone()[0]
            )
    elif name == "calendar":
        with closing(sqlite3.connect(source)) as conn:
            version = int(
                conn.execute(
                    "SELECT value FROM local_calendar_schema_meta WHERE key='schema_version'"
                ).fetchone()[0]
            )
    adapter = operational_adapter(name)
    assert (version, schema) in adapter.schema_policy().schema_sql
    assert adapter.validate(source) == ()


def seed_operational(name, source, store):
    if name == "calendar":
        cal = store.create_calendar(name="Retained calendar", timezone="UTC")
        item = store.create_item(
            calendar_id=cal.id,
            kind="event",
            title="Retained event",
            start_at="2026-12-08T10:00:00+00:00",
            end_at="2026-12-08T11:00:00+00:00",
        )
        store.upsert_recurrence(item.id, rrule="FREQ=WEEKLY;BYDAY=TU")
        store.create_annotation(item.id, author_user_id=1, body="Retained note")
        store.set_actor_local_tags(item.id, author_user_id=1, tags=["retained"])
        store.create_link(item.id, target_type="note", target_id="note-1", label="Note")
    elif name == "kanban":
        import asyncio

        asyncio.run(
            store.create_board(
                {"name": "Retained board", "client_id": "fixture-client"}
            )
        )
    elif name == "agent_runs":
        store.create_run(
            conversation_id="historical-conversation",
            agent_kind="primary",
            task="Preserve running history",
            budget={"tokens": 13},
        )
    elif name == "workspaces":
        from tldw_chatbook.Research_Workspace.contracts import QualifiedWorkspaceRef
        from tldw_chatbook.Research_Workspace.copy_models import (
            CopyOwnerRef,
            ResearchCopyConfirmation,
            ResearchCopyItem,
            ResearchCopyManifest,
        )
        from tldw_chatbook.Research_Workspace.copy_receipts import (
            ResearchCopyReceiptStore,
        )
        from tldw_chatbook.Workspaces.registry_service import (
            LocalWorkspaceRegistryService,
        )

        service = LocalWorkspaceRegistryService(store)
        service.create_workspace(
            workspace_id="historical-workspace", name="Imported workspace"
        )
        root = source.parent / "external-workspace"
        root.mkdir()
        (root / "untouched.txt").write_bytes(b"External authority is never used")
        service.add_folder_binding("historical-workspace", root, allow_write=True)
        local = QualifiedWorkspaceRef("local", "historical-workspace")
        server = QualifiedWorkspaceRef("server", "target", "server-profile", "account")
        item = ResearchCopyItem(
            CopyOwnerRef(local, "artifact", "report", version=2),
            "copy_content",
        )
        manifest = ResearchCopyManifest(local, server, (item,), "2026-11-25T00:00:00Z")
        ResearchCopyReceiptStore(store).create_from_manifest(
            manifest, ResearchCopyConfirmation(manifest.manifest_hash, confirmed=True)
        )
        link = service.link_membership(
            local.workspace_id, item_type="chatbook", item_id="report", role="output"
        )
        metadata = {
            "research_generation": {
                "operation_id": "saved-generation",
                "output_kind": "report",
                "source_snapshot": [
                    {"source_id": "source", "catalog_item_id": "42", "source_type": "media"}
                ],
                "settings_fingerprint": "a" * 64,
                "processing_route_fingerprint": "b" * 64,
                "provider": "fixture",
                "model": "model",
                "status": "complete",
            }
        }
        service.upsert_membership_metadata(replace(link, metadata=metadata))

    elif name == "subscriptions":
        store.add_subscription(
            "Inert subscription",
            "rss",
            "https://example.invalid/feed",
            auth_config={"keyring_scope": "historical-shared-scope"},
        )
    elif name == "scheduled_tasks":
        store.create_reminder_task(
            "historical-owner",
            "Queued reminder",
            schedule_kind="once",
            run_at="2099-01-01T00:00:00+00:00",
            enabled=True,
        )
    elif name == "notifications":
        store.insert_notification(
            category="automation",
            title="Durable notice",
            message="Retain notification",
            payload={"pending": True, "claim": "historical-device"},
        )
    elif name == "events":
        store.record_observer_status(
            source_authority="server",
            server_profile_id="historical-profile",
            authenticated_principal_id="historical-principal",
            stream_name="notes",
            stream_instance_id="historical-stream",
            status="running",
            details={"cursor": "cursor-23"},
        )
    elif name == "sync":
        store.record_identity_mapping(
            source_authority="server",
            server_profile_id="historical-profile",
            authenticated_principal_id="historical-principal",
            workspace_scope="historical-workspace",
            domain="notes",
            entity_type="note",
            local_entity_id="local-1",
            remote_entity_id="remote-1",
            mapping_status="confirmed",
            details={"device": "historical-device", "lease": "historical-lease"},
        )
    elif name == "file_notes":
        import hashlib

        data = b"---\r\nopaque: yes\r\n---\r\nPrivate recovery bytes\x00"
        store.upsert_file(
            "/historical/external",
            "note.md",
            data,
            content_hash=hashlib.sha256(data).hexdigest(),
            decoded_text=None,
            size=len(data),
            mtime_ns=123,
        )
        store.checkpoint(
            "/historical/external",
            "note.md",
            b"pre-edit\x00recovery",
            content_hash=hashlib.sha256(b"pre-edit\x00recovery").hexdigest(),
            session_key="old-editor-session",
        )
        store.protect("/historical/external", "note.md")
        store.mark_deleted("/historical/external", "note.md")


def dump(path):
    with closing(sqlite3.connect(path)) as conn:
        return tuple(conn.iterdump())


@pytest.mark.parametrize("name", tuple(STORES))
def test_operational_capture_keeps_history_and_does_not_replay(
    name, tmp_path, monkeypatch
):
    # Config-using owners must start with their actual selector. A cached config
    # owner cannot be rebound by the parent suite's per-test environment changes.
    source = tmp_path / (name + ".db")
    code = """import importlib, sys
from pathlib import Path
from Tests.network_guard import install, blocked_attempts
install()
import keyring
from keyring.backends.null import Keyring
keyring.set_keyring(Keyring())
from Tests.Backup_Recovery.test_operational_owners import STORES, seed_operational
name, source = sys.argv[1], Path(sys.argv[2])
module, symbol, *_ = STORES[name]
constructor = getattr(importlib.import_module('tldw_chatbook.' + module), symbol)
if name == 'agent_runs':
    from Tests.agent_runs_owner import owned_agent_runs_db
    constructor = owned_agent_runs_db
store = constructor(db_path=source) if name == 'kanban' else constructor(source)
try:
    seed_operational(name, source, store)
finally:
    if hasattr(store, 'close'):
        store.close()
assert not blocked_attempts()
"""
    subprocess.run(  # nosec B603: fixed interpreter/script; fixture values are argv.
        [sys.executable, "-c", code, name, str(source)],
        cwd=Path(__file__).resolve().parents[2],
        env=dict(os.environ),
        check=True,
        capture_output=True,
        text=True,
        timeout=45,
    )
    expected = dump(source)
    before = source.read_bytes()
    adapter = operational_adapter(name)
    authority = application_authority(tmp_path, source, monkeypatch)
    stage = tmp_path / "stage"
    stage.mkdir(mode=0o700)
    candidate = stage / "capture.db"
    item = StorageItem(
        adapter.owner_id, "profile:fixture:" + adapter.owner_id, source, "included", ()
    )
    with authority.maintenance(("core", "bootstrap.unbound"), 1) as session:
        with session.capture_scope((source,), stage):
            adapter.capture(item, candidate, Event())
            adapter.relocate(
                candidate, {"/historical/external": tmp_path / "not-created"}
            )
    if name == "workspaces":
        from tldw_chatbook.Backup_Recovery.sqlite_validation import validate_candidate

        assert validate_candidate(adapter, candidate, Event(), migrate=True) == ()
        with closing(sqlite3.connect(candidate)) as connection:
            assert connection.execute(
                "SELECT status FROM research_copy_operations"
            ).fetchall() == [("confirmed",)]
            assert connection.execute(
                "SELECT json_extract(metadata_json, '$.research_generation.operation_id') "
                "FROM workspace_memberships WHERE role='output'"
            ).fetchall() == [("saved-generation",)]
    assert adapter.activation_required
    assert source.read_bytes() == before
    assert dump(candidate) == expected
    assert not (tmp_path / "not-created").exists()
    assert not any("RecoveryRequired" in line for line in expected)


@pytest.mark.parametrize(
    "case", ["no_authority", "cancelled", "wrong_owner", "existing", "wrong_schema"]
)
def test_operational_capture_refuses_invalid_authority_and_inputs(
    operational_store, tmp_path, monkeypatch, case
):
    name, source, store = operational_store
    if hasattr(store, "close"):
        store.close()
    adapter = operational_adapter(name)
    stage = tmp_path / "stage"
    stage.mkdir(mode=0o700)
    candidate = stage / "snapshot.db"
    item = StorageItem(
        adapter.owner_id, "profile:fixture:" + adapter.owner_id, source, "included", ()
    )
    cancel = Event()
    if case == "no_authority":
        with pytest.raises(ValueError, match="capture_requires_maintenance"):
            adapter.capture(item, candidate, cancel)
        return
    if case == "cancelled":
        cancel.set()
    if case == "wrong_owner":
        item = replace(item, owner="unknown")
    if case == "existing":
        candidate.write_bytes(b"existing stays")
    if case == "wrong_schema":
        with closing(sqlite3.connect(source)) as connection:
            connection.execute("CREATE TABLE unqualified(value TEXT)")
    authority = application_authority(tmp_path, source, monkeypatch)
    with authority.maintenance(("core", "bootstrap.unbound"), 1) as session:
        with session.capture_scope((source,), stage):
            with pytest.raises((ValueError, InterruptedError, FileExistsError)):
                adapter.capture(item, candidate, cancel)
    if case == "existing":
        assert candidate.read_bytes() == b"existing stays"


@pytest.fixture(params=["local", "targets", "context", "permissions"])
def mcp_store(request, tmp_path):
    name = request.param
    source = tmp_path / (name + ".json")
    if name == "local":
        from tldw_chatbook.MCP.local_store import LocalMCPStore, LocalMCPStoreState

        store = LocalMCPStore(source)
        value = LocalMCPStoreState()
        save = lambda: store.save(value)
    elif name == "targets":
        from tldw_chatbook.MCP.server_target_store import ConfiguredServerTargetStore

        store = ConfiguredServerTargetStore(source)
        save = lambda: store.save_targets([])
    elif name == "context":
        from tldw_chatbook.MCP.unified_context_store import UnifiedMCPContextStore
        from tldw_chatbook.MCP.unified_control_models import UnifiedMCPContext

        store = UnifiedMCPContextStore(source)
        save = lambda: store.save(UnifiedMCPContext())
    else:
        from tldw_chatbook.MCP.permission_store import MCPPermissionStore

        store = MCPPermissionStore(source)
        value = store.load()
        value["profiles"]["default"]["global_default"] = "allow"
        save = lambda: store.save(value)
    save()
    return name, source, store, save


def test_actual_mcp_writers_refuse_ordinary_mutation_during_maintenance(
    mcp_store, tmp_path, monkeypatch
):
    name, source, store, save = mcp_store
    authority = application_authority(tmp_path, source, monkeypatch)
    before = source.read_bytes()
    with authority.maintenance(("core", "bootstrap.unbound"), 1):
        with pytest.raises(RuntimeError):
            save()
    assert source.read_bytes() == before


def test_mcp_capture_retains_permission_history_without_loading_store(
    mcp_store, tmp_path, monkeypatch
):
    from tldw_chatbook.MCP.recovery import recovery_adapters

    name, source, store, save = mcp_store
    expected = source.read_bytes()
    adapter = next(a for a in recovery_adapters() if a.owner_id == "mcp." + name)
    authority = application_authority(tmp_path, source, monkeypatch)
    stage = tmp_path / "stage"
    stage.mkdir(mode=0o700)
    item = StorageItem(
        adapter.owner_id, "profile:fixture:" + adapter.owner_id, source, "included", ()
    )
    target = stage / "state.json"
    with authority.maintenance(("core", "bootstrap.unbound"), 1) as session:
        with session.capture_scope((source,), stage):
            adapter.capture(item, target, Event())
            adapter.relocate(target, {"historical-scope": tmp_path / "new-scope"})
    assert target.read_bytes() == expected
    assert source.read_bytes() == expected
    assert adapter.activation_required
    assert not (tmp_path / "new-scope").exists()


def test_tree_inventory_preserves_empty_dirs_and_refuses_links(tmp_path):
    from tldw_chatbook.Backup_Recovery.file_inventory import inventory_tree

    root = tmp_path / "retained"
    root.mkdir(mode=0o700)
    (root / "empty").mkdir()
    (root / "payload").write_bytes(b"durable")
    external = tmp_path / "external"
    external.mkdir()
    (external / "never-enumerate").write_bytes(b"external")
    (root / "link").symlink_to(external, target_is_directory=True)
    entries = inventory_tree(root, owner="workspaces.change_tracking", external=False)
    assert (
        next(i for i in entries if i.path == root / "empty").status
        == "included_directory"
    )
    assert next(i for i in entries if i.path == root / "link").status == "unsupported"
    assert not any(i.path and i.path.name == "never-enumerate" for i in entries)
    assert all(i.dependencies for i in entries if i.path != root)


@pytest.mark.parametrize(
    "owner", ["workspaces.change_tracking", "agents.history", "subscriptions.assets"]
)
def test_opaque_capture_streams_real_bytes_and_preserves_empty_topology(
    owner, tmp_path, monkeypatch
):
    from tldw_chatbook.Backup_Recovery.recovery_files import _RawDeclaration

    root = tmp_path / "owned"
    root.mkdir(mode=0o700)
    (root / "empty").mkdir()
    source = root / "payload"
    source.write_bytes(b"\x00\xffrecovery\n" * (110000))
    config = {
        DISCOVERY_CONTEXT_KEY: DiscoveryContext(tmp_path / "config.toml", "fixture")
    }
    adapter = _RawDeclaration(owner)
    entries = adapter._tree(config, root)
    item = next(i for i in entries if i.path == source)
    assert all(
        i.logical_id.startswith("profile:fixture:" + owner + ":") for i in entries
    )
    authority = application_authority(tmp_path, root, monkeypatch)
    stage = tmp_path / "stage"
    stage.mkdir(mode=0o700)
    target = stage / "payload"
    with authority.maintenance(("core", "bootstrap.unbound"), 1) as session:
        with session.capture_scope((source,), stage):
            adapter.capture(item, target, Event())
    assert source.read_bytes() == target.read_bytes()
    assert (
        next(i for i in entries if i.path == root / "empty").status
        == "included_directory"
    )


def test_opaque_checker_observes_actual_limit_and_cancel(tmp_path):
    from tldw_chatbook.Backup_Recovery.storage_admission import _check_recovery_file

    source = tmp_path / "payload"
    source.write_bytes(b"x" * 1048577)
    with pytest.raises(ValueError, match="byte_limit"):
        _check_recovery_file("agents.history", source, max_bytes=1048576)
    cancel = Event()
    cancel.set()
    with pytest.raises(InterruptedError, match="cancelled"):
        _check_recovery_file("agents.history", source, max_bytes=1048577, cancel=cancel)


def test_aggregate_declared_tree_accepts_only_explicit_same_profile_topology(tmp_path):
    from tldw_chatbook.Backup_Recovery.inventory import classify_entries
    from tldw_chatbook.Backup_Recovery.recovery_files import _RawDeclaration

    root = tmp_path / "owned"
    root.mkdir(mode=0o700)
    (root / "empty").mkdir()
    (root / "payload").write_bytes(b"keep")
    selector = tmp_path / "config.toml"
    selector.write_text('[general]\nusers_name="fixture"\n')
    config = {DISCOVERY_CONTEXT_KEY: DiscoveryContext(selector, "fixture")}
    entries = _RawDeclaration("agents.history")._tree(config, root)
    config_item = StorageItem(
        "config", "profile:fixture:config", selector, "included", ()
    )
    assert classify_entries((config_item, *entries)).complete
    child = next(i for i in entries if i.path == root / "payload")
    for damaged in (
        replace(child, dependencies=(config_item.logical_id,)),
        replace(child, owner="other"),
        replace(child, logical_id=child.logical_id.replace("fixture", "other")),
    ):
        assert (
            "overlapping_owner_roots"
            in classify_entries(
                (config_item, *(damaged if i is child else i for i in entries))
            ).issues
        )


def test_subscription_site_config_manager_schema_is_qualified(tmp_path, monkeypatch):
    _run_stable_config_case(tmp_path, "_subscription_site_config_manager_roundtrip")


def _run_stable_config_case(tmp_path, name):
    """Exercise config-owning services before any per-test source retargeting."""
    script = """import sys
from pathlib import Path
import pytest
from Tests.real_profile_guard import install as profile_guard, take_violations
from Tests.network_guard import install as network_guard, blocked_attempts
profile_guard()
network_guard()
from Tests.Backup_Recovery import test_operational_owners as cases
with pytest.MonkeyPatch.context() as patches:
    getattr(cases, sys.argv[1])(Path(sys.argv[2]), patches)
assert not take_violations() and not blocked_attempts()
"""
    result = subprocess.run(
        [sys.executable, "-c", script, name, str(tmp_path)],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=45,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _subscription_site_config_manager_roundtrip(tmp_path, monkeypatch):
    from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
    from tldw_chatbook.Subscriptions.site_config_manager import SiteConfigManager

    source = tmp_path / "subscriptions.db"
    store = SubscriptionsDB(source)
    store.add_subscription(
        "Retain site definitions", "rss", "https://example.invalid/feed"
    )
    store.close()
    manager = SiteConfigManager(str(source))
    from tldw_chatbook.Subscriptions.site_config_manager import SiteConfig

    assert manager.save_config(
        SiteConfig("example.invalid", {"notes": "Historical site definition"})
    )
    manager.db.close()
    assert operational_adapter("subscriptions").validate(source) == ()
    adapter = operational_adapter("subscriptions")
    expected = dump(source)
    authority = application_authority(tmp_path, source, monkeypatch)
    stage = tmp_path / "hybrid-stage"
    stage.mkdir(mode=0o700)
    candidate = stage / "hybrid.db"
    item = StorageItem(
        adapter.owner_id, "profile:fixture:" + adapter.owner_id, source, "included", ()
    )
    with authority.maintenance(("core", "bootstrap.unbound"), 1) as session:
        with session.capture_scope((source,), stage):
            adapter.capture(item, candidate, Event())
    assert dump(candidate) == expected
    with closing(sqlite3.connect(candidate)) as connection:
        connection.execute(
            "UPDATE db_schema_version SET version=41 WHERE schema_name='rag_char_chat_schema'"
        )
        connection.commit()
    with authority.maintenance(("core", "bootstrap.unbound"), 1) as session:
        with session.capture_scope((source,), stage):
            assert adapter.validate(candidate) == ("unsupported_schema_version",)


def test_schema_catalog_alternatives_are_complete_and_ordered():
    from tldw_chatbook.DB.recovery_sqlite import _validate_sqlite

    with closing(sqlite3.connect(":memory:")) as connection:
        connection.execute("CREATE TABLE a(value TEXT)")
        connection.execute("CREATE TABLE b(value TEXT)")
        schema = tuple(
            r[0]
            for r in connection.execute(
                "SELECT sql FROM sqlite_schema WHERE sql IS NOT NULL ORDER BY type,name"
            )
        )
        assert _validate_sqlite(
            connection, (0,), ((0, schema[:1]), (0, schema[1:]))
        ) == ("unsupported_schema",)
        assert _validate_sqlite(connection, (0,), ((0, tuple(reversed(schema))),)) == (
            "unsupported_schema",
        )
        assert _validate_sqlite(connection, (0,), ((0, schema[:1]), (0, schema))) == ()


def test_core_notes_dependencies_use_qualified_exact_peer_ids(tmp_path):
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
    from tldw_chatbook.DB.recovery_core import core_adapters
    from tldw_chatbook.Notes.file_notes_replica import FileNotesReplica

    source = tmp_path / "core.db"
    store = CharactersRAGDB(source, "fixture")
    note = store.add_note("Bound note", "Retained")
    with store.transaction() as connection:
        connection.execute(
            "UPDATE notes SET file_path_on_disk='/historical/never-opened.md' WHERE id=?",
            (note,),
        )
    store.close()
    peer = tmp_path / "file_notes.sqlite"
    replica = FileNotesReplica(peer)
    replica.close()
    config = {
        DISCOVERY_CONTEXT_KEY: DiscoveryContext(tmp_path / "config.toml", "fixture"),
        "database": {"chachanotes_db_path": str(source)},
    }
    adapter = next(a for a in core_adapters() if a.owner_id == "db.chachanotes.primary")
    item = adapter.discover(config)[0]
    key = "profile:fixture:notes.file_notes"
    assert key in item.dependencies
    assert "profile:fixture:notes.sync_bindings" in item.dependencies
    assert adapter.validate_dependencies(item, source, {key: peer}) == ()
    assert adapter.validate_dependencies(
        item, source, {key.replace("fixture", "other"): peer}
    ) == ("dependency_unavailable",)
    assert adapter.validate_dependencies(item, source, {}) == (
        "dependency_unavailable",
    )


def test_note_managed_membership_capture_is_immutable_history(tmp_path, monkeypatch):
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
    from tldw_chatbook.Notes.note_folder_repository import LocalNoteFolderRepository
    from Tests.Notes.test_note_folder_repository import _attach_membership
    from tldw_chatbook.Notes.recovery import recovery_adapters

    source = tmp_path / "notes.db"
    store = CharactersRAGDB(source, "fixture")
    repo = LocalNoteFolderRepository(store)
    manual = repo.create_folder(name="Manual", parent_id=None)
    managed = repo.create_folder(name="Managed", parent_id=None)
    note = store.add_note("Historical memberships", "Recovery content")
    _attach_membership(repo, folder_id=manual.folder_id, note_id=note)
    _attach_membership(
        repo,
        folder_id=managed.folder_id,
        note_id=note,
        ownership="managed",
        owner_id="old-device-root",
        owner_active=False,
    )
    store.close()
    expected = dump(source)
    adapter = next(
        a for a in recovery_adapters() if a.owner_id == "notes.sync_bindings"
    )
    authority = application_authority(tmp_path, source, monkeypatch)
    stage = tmp_path / "stage"
    stage.mkdir(mode=0o700)
    candidate = stage / "notes.db"
    item = StorageItem(
        adapter.owner_id, "profile:fixture:" + adapter.owner_id, source, "included", ()
    )
    with authority.maintenance(("core", "bootstrap.unbound"), 1) as session:
        with session.capture_scope((source,), stage):
            adapter.capture(item, candidate, Event())
            adapter.relocate(candidate, {"old-device-root": tmp_path / "never-created"})
    assert dump(candidate) == expected
    assert not (tmp_path / "never-created").exists()
    with closing(sqlite3.connect(candidate)) as connection:
        assert set(
            connection.execute(
                "SELECT ownership,owner_id,owner_active FROM note_folder_memberships"
            )
        ) == {("manual", "", 1), ("managed", "old-device-root", 0)}


def test_briefing_cleanup_cannot_mutate_owned_bytes_in_maintenance(
    tmp_path, monkeypatch
):
    from tldw_chatbook.Subscriptions.briefing_audio import _remove_file_quietly

    source = tmp_path / "audio.wav"
    source.write_bytes(b"not replayed")
    authority = application_authority(tmp_path, source, monkeypatch)
    with authority.maintenance(("core", "bootstrap.unbound"), 1):
        with pytest.raises(RuntimeError):
            _remove_file_quietly(source)
    assert source.read_bytes() == b"not replayed"
    _remove_file_quietly(source)
    assert not source.exists()


def test_pet_owner_discovers_only_its_files_beside_the_config(tmp_path):
    """TASK-42000: the pet files are the profile's, beside its config; the
    folder's other files belong to other owners and are not claimed.
    TASK-42114: the dated copies are the store's own rotating backups, listed
    as intentionally excluded so a backup never binds a root the store
    deletes."""
    from tldw_chatbook.Widgets.Tamagotchi.recovery import recovery_adapters

    folder = tmp_path / "profile"
    folder.mkdir()
    config = {DISCOVERY_CONTEXT_KEY: DiscoveryContext(folder / "config.toml", "fixture")}
    adapter = recovery_adapters()[0]
    absent = adapter.discover(config)
    assert [(item.path, item.status) for item in absent] == [
        (folder / "tamagotchi_pets.json", "unused")
    ]
    assert absent[0].dependencies == ("profile:fixture:config",)
    for name in (
        "tamagotchi_pets.json",
        "tamagotchi_pets.backup_20260101_121314.json",
        "tamagotchi_pets.seeded",
        "recent_emojis.json",
        "unrecognized.sqlite",
    ):
        (folder / name).write_bytes(b"{}")
    assert [(item.logical_id, item.status) for item in adapter.discover(config)] == [
        ("profile:fixture:tamagotchi.config", "included"),
        (
            "profile:fixture:tamagotchi.config:"
            "tamagotchi_pets.backup_20260101_121314.json",
            "intentionally_excluded",
        ),
        ("profile:fixture:tamagotchi.config:seeded", "included"),
    ]


def test_pet_owner_reports_a_missing_config_folder_as_no_pets(tmp_path):
    """TASK-42000: before the profile's config folder exists, its pet file is
    absent (unused), not an unreadable folder that blocks a backup."""
    from tldw_chatbook.Widgets.Tamagotchi.recovery import recovery_adapters

    folder = tmp_path / "not-yet"
    config = {DISCOVERY_CONTEXT_KEY: DiscoveryContext(folder / "config.toml", "fixture")}
    items = recovery_adapters()[0].discover(config)
    assert [(item.path, item.status) for item in items] == [
        (folder / "tamagotchi_pets.json", "unused")
    ]


def _pet_profile(tmp_path, monkeypatch, name="profile"):
    """A profile config folder and the old shared pet folder (TASK-42000)."""
    from tldw_chatbook import config

    folder = tmp_path / name
    folder.mkdir(mode=0o700)
    home = tmp_path / "home"
    monkeypatch.setattr(
        config, "_get_effective_config_path", lambda: folder / "config.toml"
    )
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("APPDATA", str(home / "AppData" / "Roaming"))
    shared = (
        home / "AppData" / "Roaming" if os.name == "nt" else home / ".config"
    ) / "tldw_chatbook"
    shared.mkdir(parents=True, mode=0o700)
    return folder, shared


def _pet_files(folder):
    """Each file's bytes, inode and mtime: an unchanged folder keeps all three."""
    return {
        path.name: (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns)
        for path in folder.iterdir()
    }


def test_pet_store_copies_the_old_shared_pets_once(tmp_path, monkeypatch):
    """TASK-42000 AC#4 and seed-once: a profile with no pet files starts from
    one copy of the old shared pets; removing them later never brings them
    back, and the shared files never change."""
    from tldw_chatbook.Widgets.Tamagotchi.tamagotchi_storage import ConfigFileStorage

    folder, shared = _pet_profile(tmp_path, monkeypatch)
    pet = {"name": "Bit", "happiness": 70, "hunger": 30, "energy": 80, "health": 90}
    (shared / "tamagotchi_pets.json").write_text(json.dumps({"bit": pet}))
    (shared / "tamagotchi_pets.backup_20260101_000000.json").write_text("{}")
    before = _pet_files(shared)
    store = ConfigFileStorage()
    assert store.filepath == folder / "tamagotchi_pets.json"
    assert store.load("bit") == pet
    # Only the current file is copied, and the copy is recorded.
    assert sorted(path.name for path in folder.iterdir()) == [
        "tamagotchi_pets.json",
        "tamagotchi_pets.seeded",
    ]
    assert _pet_files(shared) == before
    # The profile's pets are removed (by hand, or by a Replace from a backup
    # without pets), and the app starts again.
    for path in folder.glob("tamagotchi_pets*.json"):
        path.unlink()
    assert ConfigFileStorage().list_pets() == []
    assert _pet_files(shared) == before


@pytest.mark.parametrize("own", ["current", "dated", "marker"])
def test_pet_store_never_copies_into_a_profile_with_pet_files(
    tmp_path, monkeypatch, own
):
    """TASK-42000: a profile with pet files of its own, or one that already
    took its copy, is never seeded from the old shared pets."""
    from tldw_chatbook.Widgets.Tamagotchi.tamagotchi_storage import ConfigFileStorage

    folder, shared = _pet_profile(tmp_path, monkeypatch)
    (shared / "tamagotchi_pets.json").write_text('{"old": {"name": "Old"}}')
    leaf = {
        "current": "tamagotchi_pets.json",
        "dated": "tamagotchi_pets.backup_20260101_000000.json",
        "marker": "tamagotchi_pets.seeded",
    }[own]
    (folder / leaf).write_text('{"own": {"name": "Own"}}')
    store = ConfigFileStorage()
    assert store.filepath == folder / "tamagotchi_pets.json"
    assert store.list_pets() == (["own"] if own == "current" else [])
    assert (folder / "tamagotchi_pets.seeded").exists()


@pytest.mark.parametrize("failure", ["unreadable", "publication"])
def test_a_failed_pet_copy_writes_nothing_and_the_next_start_retries(
    tmp_path, monkeypatch, failure
):
    """TASK-42000: a copy that fails half-way leaves the profile without pet
    files or marker, so the next start copies again."""
    from tldw_chatbook.Backup_Recovery import raw_participants as raw
    from tldw_chatbook.Widgets.Tamagotchi.tamagotchi_storage import ConfigFileStorage

    if failure == "unreadable" and (os.name == "nt" or os.geteuid() == 0):
        pytest.skip("needs a file permission the user cannot override")
    folder, shared = _pet_profile(tmp_path, monkeypatch)
    old = shared / "tamagotchi_pets.json"
    old.write_text('{"old": {"name": "Old"}}')
    real = raw.replace
    if failure == "unreadable":
        old.chmod(0)
    else:

        def refuse(operation, temporary, destination, **kwargs):
            if destination.name == "tamagotchi_pets.json":
                raise OSError("publication failed")
            return real(operation, temporary, destination, **kwargs)

        monkeypatch.setattr(raw, "replace", refuse)
    with pytest.raises(OSError):
        ConfigFileStorage()
    assert list(folder.iterdir()) == []
    old.chmod(0o600)
    monkeypatch.setattr(raw, "replace", real)
    assert ConfigFileStorage().list_pets() == ["old"]


@pytest.mark.parametrize("held", ["directory", "locked_file"])
def test_a_windows_refusal_at_the_old_shared_pet_path(tmp_path, monkeypatch, held):
    """TASK-42023: Windows refuses to open a directory with PermissionError,
    as it refuses a file another process holds. A directory is nothing to
    copy; a file that cannot be read is a failed read, so nothing is written
    and the next start retries. The refusal is simulated on every platform."""
    from tldw_chatbook.Widgets.Tamagotchi import tamagotchi_storage as storage

    folder, shared = _pet_profile(tmp_path, monkeypatch)
    old = shared / "tamagotchi_pets.json"
    if held == "directory":
        old.mkdir()
    else:
        old.write_text('{"old": {"name": "Old"}}')
    real_open = os.open

    def windows_open(path, flags, *args, **kwargs):
        if Path(path) == old:
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        return real_open(path, flags, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(storage.os, "open", windows_open)
        if held == "directory":
            assert storage.ConfigFileStorage().list_pets() == []
            assert (folder / "tamagotchi_pets.seeded").exists()
            return
        with pytest.raises(PermissionError):
            storage.ConfigFileStorage()
    assert os.open is real_open
    assert list(folder.iterdir()) == []
    assert storage.ConfigFileStorage().list_pets() == ["old"]


def test_a_registered_file_a_replace_retired_contains_nothing(tmp_path):
    """TASK-42000: a profile's registered roots can name a single file beside
    its config; after a Replace retires that file, admission checks treat it
    as containing nothing instead of failing every later write."""
    from tldw_chatbook.Backup_Recovery.storage_admission import _contains_capture_path

    retired = tmp_path / "tamagotchi_pets.json"
    try:
        contained = _contains_capture_path((retired,), tmp_path)
    except OSError as error:
        contained = error
    assert contained is False


def test_pet_store_persists_in_a_dot_named_config_folder(tmp_path, monkeypatch):
    """TASK-42000 review: a profile whose config folder is dot-named
    (TLDW_CONFIG_PATH=~/.tldw/config.toml) keeps its pets across starts."""
    from tldw_chatbook.Widgets.Tamagotchi.tamagotchi_storage import ConfigFileStorage

    folder, _ = _pet_profile(tmp_path, monkeypatch, ".tldw")
    stores = []
    for _ in range(2):
        try:
            stores.append(ConfigFileStorage())
        except ValueError as error:
            stores.append(error)
    assert all(isinstance(store, ConfigFileStorage) for store in stores), stores
    assert stores[0].filepath == folder / "tamagotchi_pets.json"
    assert stores[0].save("bit", {"name": "Bit"})
    assert stores[1].load("bit")["name"] == "Bit"


@pytest.mark.timeout(60)
def test_pet_store_copy_treats_a_fifo_as_nothing_to_copy(tmp_path, monkeypatch):
    """TASK-42000 review: a FIFO at the old shared path never blocks the
    copy; it counts as nothing to copy."""
    from tldw_chatbook.Widgets.Tamagotchi.tamagotchi_storage import ConfigFileStorage

    if not hasattr(os, "mkfifo"):
        pytest.skip("no FIFOs on this platform")
    folder, shared = _pet_profile(tmp_path, monkeypatch)
    os.mkfifo(shared / "tamagotchi_pets.json")
    store = ConfigFileStorage()
    assert store.list_pets() == []
    assert (folder / "tamagotchi_pets.seeded").exists()


def test_pet_store_follows_no_link_out_of_place(tmp_path, monkeypatch):
    """TASK-42000: the copy never follows a link at the old shared path, and a
    pet file that resolves outside the profile's folder is refused."""
    from tldw_chatbook.Widgets.Tamagotchi.tamagotchi_storage import ConfigFileStorage

    folder, shared = _pet_profile(tmp_path, monkeypatch)
    outside = tmp_path / "outside.json"
    outside.write_text('{"elsewhere": {"name": "Elsewhere"}}')
    (shared / "tamagotchi_pets.json").symlink_to(outside)
    store = ConfigFileStorage()
    assert store.filepath == folder / "tamagotchi_pets.json"
    assert store.list_pets() == []
    store.filepath.unlink()
    store.filepath.symlink_to(outside)
    with pytest.raises(ValueError, match="outside the allowed directory"):
        ConfigFileStorage()
    assert outside.read_text() == '{"elsewhere": {"name": "Elsewhere"}}'


def _is_registered_footer_pet_constructor(relative, tree, call):
    """Allow only the installed footer's unmodified default storage binding."""
    import ast

    if relative != "Widgets/AppFooterStatus.py" or not (
        isinstance(call.func, ast.Name)
        and call.func.id == "ConfigFileStorage"
        and not call.args
        and not call.keywords
    ):
        return False
    classes = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "AppFooterStatus"
    ]
    if len(classes) != 1:
        return False
    methods = [
        node
        for node in classes[0].body
        if isinstance(node, ast.FunctionDef) and node.name == "_build_tamagotchi"
    ]
    if len(methods) != 1:
        return False
    method = methods[0]
    parents = {
        child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)
    }
    assignment = parents.get(call)
    block = parents.get(assignment)
    if not (
        isinstance(assignment, ast.Assign)
        and len(assignment.targets) == 1
        and isinstance(assignment.targets[0], ast.Name)
        and assignment.targets[0].id == "storage"
        and isinstance(block, ast.Try)
        and parents.get(block) is method
        and assignment in block.body
    ):
        return False
    index = block.body.index(assignment)
    imported = block.body[index - 1] if index else None
    if not (
        isinstance(imported, ast.ImportFrom)
        and imported.level == 1
        and imported.module == "Tamagotchi.tamagotchi_storage"
        and [(alias.name, alias.asname) for alias in imported.names]
        == [("ConfigFileStorage", None)]
    ):
        return False
    for node in ast.walk(method):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if node is not imported and any(
                (alias.asname or alias.name.split(".")[0]) == "ConfigFileStorage"
                for alias in node.names
            ):
                return False
        elif (
            (
                isinstance(node, ast.Name)
                and node.id == "ConfigFileStorage"
                and isinstance(node.ctx, (ast.Store, ast.Del))
            )
            or (
                isinstance(
                    node,
                    (
                        ast.FunctionDef,
                        ast.AsyncFunctionDef,
                        ast.ClassDef,
                        ast.ExceptHandler,
                    ),
                )
                and node.name == "ConfigFileStorage"
            )
            or (isinstance(node, ast.arg) and node.arg == "ConfigFileStorage")
            or (
                isinstance(node, (ast.Global, ast.Nonlocal))
                and "ConfigFileStorage" in node.names
            )
        ):
            return False
    return True


def test_dormant_tamagotchi_path_constructors_have_no_installed_call_sites():
    import ast

    root = Path(__file__).resolve().parents[2] / "tldw_chatbook"
    calls = []
    installed = []
    for path in root.rglob("*.py"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(path.read_text())
        relative = path.relative_to(root).as_posix()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and (
                getattr(node.func, "id", None) or getattr(node.func, "attr", None)
            ) in ("SQLiteStorage", "JSONStorage", "ConfigFileStorage", "NotesMirror"):
                if _is_registered_footer_pet_constructor(relative, tree, node):
                    installed.append(relative)
                else:
                    calls.append((relative, node.lineno))
    # 94e25526d9 (TASK-32905) mounted the footer pet on ConfigFileStorage, whose
    # path is the installed tamagotchi.config backup owner (TASK-40306 review).
    assert calls == [], (
        "New durable pet wiring requires a locator and recovery qualification"
    )
    assert installed == ["Widgets/AppFooterStatus.py"]


@pytest.mark.parametrize(
    "mode",
    [
        "file",
        "class",
        "method",
        "positional",
        "keyword",
        "star_args",
        "star_keywords",
        "qualified",
        "foreign_import",
        "aliased_import",
        "rebound",
        "nested",
        "extra",
        "sqlite",
        "json",
        "notes",
    ],
)
def test_footer_pet_constructor_exception_rejects_unqualified_wiring(mode):
    import ast

    root = Path(__file__).resolve().parents[2] / "tldw_chatbook"
    relative = "Widgets/AppFooterStatus.py"
    source = (root / relative).read_text()
    changes = {
        "class": ("class AppFooterStatus(Widget):", "class OtherFooter(Widget):"),
        "method": ("def _build_tamagotchi(self)", "def _other_pet(self)"),
        "positional": ("ConfigFileStorage()", 'ConfigFileStorage("other")'),
        "keyword": ("ConfigFileStorage()", 'ConfigFileStorage(app_name="other")'),
        "star_args": ("ConfigFileStorage()", "ConfigFileStorage(*args)"),
        "star_keywords": ("ConfigFileStorage()", "ConfigFileStorage(**kwargs)"),
        "qualified": (
            "storage = ConfigFileStorage()",
            "storage = module.ConfigFileStorage()",
        ),
        "foreign_import": (
            "from .Tamagotchi.tamagotchi_storage import ConfigFileStorage",
            "from .other_storage import ConfigFileStorage",
        ),
        "aliased_import": (
            "import ConfigFileStorage",
            "import ConfigFileStorage as OtherStorage",
        ),
        "rebound": (
            "storage = ConfigFileStorage()",
            "ConfigFileStorage = JSONStorage\n            storage = ConfigFileStorage()",
        ),
        "nested": (
            "storage = ConfigFileStorage()",
            "def nested():\n                storage = ConfigFileStorage()",
        ),
        "extra": (
            "storage = ConfigFileStorage()",
            "storage = ConfigFileStorage()\n            other = ConfigFileStorage()",
        ),
        "sqlite": ("storage = ConfigFileStorage()", "storage = SQLiteStorage()"),
        "json": ("storage = ConfigFileStorage()", "storage = JSONStorage()"),
        "notes": ("storage = ConfigFileStorage()", "storage = NotesMirror()"),
    }
    if mode == "file":
        relative = "Widgets/OtherFooter.py"
    else:
        before, after = changes[mode]
        assert source.count(before) == 1
        source = source.replace(before, after, 1)
    tree = ast.parse(source)
    blocked = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and (getattr(node.func, "id", None) or getattr(node.func, "attr", None))
        in ("SQLiteStorage", "JSONStorage", "ConfigFileStorage", "NotesMirror")
        and not _is_registered_footer_pet_constructor(relative, tree, node)
    ]
    assert blocked


def test_subscriptions_complete_audio_requires_exact_profile_payload(tmp_path):
    from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
    from tldw_chatbook.Subscriptions.recovery import recovery_adapters
    from tldw_chatbook.Backup_Recovery.inventory import classify_entries

    base = tmp_path / "data"
    root = base / "fixture"
    root.mkdir(parents=True)
    source = root / "subscriptions.db"
    store = SubscriptionsDB(source)
    from tldw_chatbook.Subscriptions.watchlist_bundle_service import (
        WatchlistBundleService,
    )

    watchlist = WatchlistBundleService(store).create(name="Retained watchlist")["id"]
    briefing = store.insert_briefing(watchlist)
    script = store.insert_briefing_script(
        briefing, preset_id=None, preset_name="Historical", roster_snapshot_json="{}"
    )
    audio = store.create_briefing_audio(script, voice_snapshot_json="{}")
    path = root / "briefing_audio" / f"script-{script}-audio-{audio}.wav"
    store.update_briefing_audio(audio, status="complete", file_path=str(path))
    store.close()
    selector = tmp_path / "config.toml"
    selector.write_text("")
    config = {
        DISCOVERY_CONTEXT_KEY: DiscoveryContext(selector, "fixture"),
        "general": {"users_name": "fixture"},
        "paths": {"data_dir": str(base)},
        "database": {"subscriptions_db_path": str(source)},
    }
    db_adapter = operational_adapter("subscriptions")
    raw = recovery_adapters()[0]
    item = db_adapter.discover(config)[0]
    assert item.status == "included"
    config_item = StorageItem(
        "config", "profile:fixture:config", selector, "included", ()
    )
    assert not classify_entries((config_item, item, *raw.discover(config))).complete
    path.parent.mkdir()
    path.write_bytes(b"RIFF retained original audio")
    entries = raw.discover(config)
    assert classify_entries((config_item, item, *entries)).complete
    peer = next(e for e in entries if e.path == path)
    assert db_adapter.validate_dependencies(item, source, {peer.logical_id: path}) == ()
    assert db_adapter.validate_dependencies(
        item, source, {peer.logical_id.replace("fixture", "other"): path}
    ) == ("dependency_unavailable",)
    assert db_adapter.validate_dependencies(item, source, {}) == (
        "dependency_unavailable",
    )


def test_shadow_git_real_process_holds_ordinary_admission_until_exit(
    tmp_path, monkeypatch
):
    import shutil, time, threading
    from tldw_chatbook.Workspaces.change_tracking import ShadowRepoService

    entered = tmp_path / "entered"
    release = tmp_path / "release"
    executable = tmp_path / "git-wrapper"
    executable.write_text(
        "#!"
        + sys.executable
        + "\nimport os,time\nfrom pathlib import Path\nPath("
        + repr(str(entered))
        + ").touch()\nwhile not Path("
        + repr(str(release))
        + ").exists(): time.sleep(0.01)\nos.execv("
        + repr(shutil.which("git"))
        + ",["
        + repr(shutil.which("git"))
        + ']+__import__("sys").argv[1:])\n'
    )
    executable.chmod(0o700)
    work = tmp_path / "external"
    work.mkdir()
    (work / "unchanged").write_bytes(b"not captured")
    owned = tmp_path / "change_review"
    owned.mkdir(mode=0o700)
    repo = ShadowRepoService(
        data_dir=owned, git_executable=str(executable)
    ).repo_for_root(work)
    authority = application_authority(tmp_path, owned, monkeypatch)
    errors = []

    def invoke():
        try:
            repo._run("--version")
        except BaseException as exc:
            errors.append(exc)

    worker = threading.Thread(target=invoke)
    worker.start()
    try:
        deadline = time.monotonic() + 5
        while not entered.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert entered.exists()
        with pytest.raises((TimeoutError, RuntimeError)):
            with authority.maintenance(("core", "bootstrap.unbound"), 0.1):
                pass
    finally:
        release.touch()
        worker.join(10)
    assert not worker.is_alive() and not errors
    with authority.maintenance(("core", "bootstrap.unbound"), 1):
        with pytest.raises(RuntimeError):
            repo.ensure_initialized()
    assert not repo.git_dir.exists()
    assert (work / "unchanged").read_bytes() == b"not captured"


@pytest.mark.parametrize(
    "package",
    [
        "Sync_Interop",
        "Notifications",
        "Workspaces",
        "Kanban_Interop",
        "Widgets.Tamagotchi",
    ],
)
def test_lazy_operational_public_exports_preserve_object_identity(package):
    module = importlib.import_module("tldw_chatbook." + package)
    for name, (relative, symbol) in module._EXPORTS.items():
        assert getattr(module, name) is getattr(
            importlib.import_module(relative, module.__name__), symbol
        )


@pytest.mark.parametrize("available", [True, False])
def test_subscriptions_lazy_optional_group_preserves_importerror_contract(available):
    # Only the optional dependency group is replaced; base exports are real.
    code = (
        """import importlib,sys,types
package=importlib.import_module('tldw_chatbook.Subscriptions')
assert 'tldw_chatbook.config' not in sys.modules
original=package.import_module
sentinels={}
def optional(name,base):
    if name in ('.monitoring_engine','.security'):
        if not AVAILABLE: raise ImportError('optional dependency unavailable')
        if name not in sentinels:
            sentinels[name]=types.SimpleNamespace(**{symbol:object() for module,symbol in package._OPTIONAL.values() if module==name})
        return sentinels[name]
    return original(name,base)
package.import_module=optional
assert package._CORE_AVAILABLE is AVAILABLE
assert set(package.__all__)==set(package._BASE)|(set(package._OPTIONAL) if AVAILABLE else set())
for name,(relative,symbol) in package._BASE.items():
    assert getattr(package,name) is getattr(original(relative,package.__name__),symbol)
if AVAILABLE:
    for name,(relative,symbol) in package._OPTIONAL.items():assert getattr(package,name) is getattr(sentinels[relative],symbol)
else:
    assert not hasattr(package,'FeedMonitor')
""".replace("is AVAILABLE", "is " + repr(available))
        .replace("if AVAILABLE", "if " + repr(available))
        .replace("not AVAILABLE", "not " + repr(available))
    )
    result = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=Path(__file__).resolve().parents[2],
        env=dict(os.environ),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_registered_core_and_notes_cohort_preserves_proven_physical_identity(
    tmp_path, monkeypatch
):
    from tldw_chatbook.Backup_Recovery import inventory, owner_registry
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
    from tldw_chatbook.DB.recovery_core import core_adapters
    from tldw_chatbook.Notes.recovery import recovery_adapters

    source = tmp_path / "notes.db"
    store = CharactersRAGDB(source, "fixture")
    store.close()
    selector = tmp_path / "config.toml"
    selector.write_text(
        "[database]\nchachanotes_db_path=" + json.dumps(str(source)) + "\n"
    )
    monkeypatch.setattr(owner_registry, "_adapters", {})
    owner_registry.register(core_adapters()[0])
    owner_registry.register(
        next(a for a in recovery_adapters() if a.owner_id == "notes.sync_bindings")
    )
    found = inventory.discover((selector,))
    cohort = [
        i
        for i in found.items
        if i.owner in ("db.chachanotes.primary", "notes.sync_bindings")
    ]
    assert len(cohort) == 2
    assert all(i.path == source and i.status == "included" for i in cohort)
    assert len({i.shared_group for i in cohort}) == 1
    assert not {
        "undeclared_alias",
        "shared_identity_mismatch",
        "invalid_shared_declaration",
    } & set(found.issues)
    damaged = tuple(
        replace(i, shared_group="forged") if i.owner == "notes.sync_bindings" else i
        for i in cohort
    )
    assert inventory._merge_chachanotes_cohort(damaged)[1] == (
        "invalid_shared_declaration",
    )


def test_real_pet_and_execution_history_writers_are_excluded(tmp_path, monkeypatch):
    from tldw_chatbook.Widgets.Tamagotchi.tamagotchi_storage import ConfigFileStorage
    from tldw_chatbook.MCP.execution_log import MCPExecutionLog
    from Tests.MCP.test_execution_log import _record

    from tldw_chatbook import config

    folder = tmp_path / "pets"
    folder.mkdir()
    monkeypatch.setattr(
        config, "_get_effective_config_path", lambda: folder / "config.toml"
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    pet = ConfigFileStorage()
    assert pet.save("pet", {"name": "Retained pet"})
    history = MCPExecutionLog(pet.filepath.parent / "mcp_execution_log.jsonl")
    history.append(_record("historical-tool"))
    before = {p: p.read_bytes() for p in pet.filepath.parent.iterdir() if p.is_file()}
    authority = application_authority(tmp_path, pet.filepath.parent, monkeypatch)
    with authority.maintenance(("core", "bootstrap.unbound"), 1):
        for write in (
            lambda: pet.save("pet", {"name": "Changed"}),
            lambda: history.append(_record("new-tool")),
            lambda: history.read_recent(),
        ):
            with pytest.raises(RuntimeError):
                write()
    assert {p: p.read_bytes() for p in before} == before


def test_run_log_real_bound_writer_is_excluded(tmp_path, monkeypatch):
    _run_log_real_bound_writer_is_excluded(tmp_path, monkeypatch)


def _run_log_real_bound_writer_is_excluded(tmp_path, monkeypatch):
    from Tests.Backup_Recovery.test_home_citation_retirement import _run
    from Tests.Backup_Recovery.test_runtime_startup_handoff import _SCRIPT

    # Config imports retain process-startup admission. Only the actual app's
    # settled coordinator can yield it for native maintenance; this fixture
    # therefore uses the existing full handoff instead of retargeting a live
    # config source or manually closing its startup lease.
    setup = '''
    from pathlib import Path
    from tldw_chatbook.Agents.run_log import RunLogWriter
    log_root = Path.home() / "run-log-fixture"
    log_root.mkdir()
    writer = RunLogWriter(root=log_root, dir_name="agent-runs")
    writer.bind("historical-run")
    assert writer.is_active
    assert writer.append(run_id="historical-run", kind="primary", type="model",
                         content="Retained body") == 1
    before = {p: p.read_bytes() for p in log_root.rglob("*") if p.is_file()}
    assert before
'''
    refused = '''
        # The harness has entered real exclusive native maintenance and
        # positively retired startup through the installed runtime owner.
        assert writer.append(run_id="historical-run", kind="primary", type="model",
                             content="Not admitted") is None
        assert not writer.is_active
        writer.close()
        assert {p: p.read_bytes() for p in before} == before
'''
    assert _SCRIPT.count("    runtime = RuntimeMaintenance(app)") == 1
    assert _SCRIPT.count("        assert not storage._startups") == 1
    script = _SCRIPT.replace(
        "    runtime = RuntimeMaintenance(app)",
        setup + "\n    runtime = RuntimeMaintenance(app)",
    ).replace(
        "        assert not storage._startups",
        "        assert not storage._startups\n" + refused,
    )
    _run(tmp_path, "startup", "resume", script=script)


def test_pet_constructor_does_not_create_parent_before_admission(tmp_path, monkeypatch):
    from tldw_chatbook.Widgets.Tamagotchi.tamagotchi_storage import JSONStorage

    owned = tmp_path / "pets"
    owned.mkdir()
    target = owned / "new" / "pet.json"
    authority = application_authority(tmp_path, owned, monkeypatch)
    with authority.maintenance(("core", "bootstrap.unbound"), 1):
        with pytest.raises(RuntimeError):
            JSONStorage(str(target))
    assert not target.parent.exists()


def test_current_notes_device_authority_is_excluded_from_inventory(tmp_path):
    from tldw_chatbook.Backup_Recovery.profile_paths import user_data_dir
    from tldw_chatbook.Notes.notes_device_state_store import (
        NotesDeviceStateStore,
        NotesSyncStoreSetting,
    )
    from tldw_chatbook.Notes.recovery import recovery_adapters

    data = tmp_path / "data"
    data.mkdir(mode=0o700)
    config = {"paths": {"data_dir": str(data)}, "general": {"users_name": "fixture"}}
    profile = user_data_dir(config)
    profile.mkdir(mode=0o700)
    config[DISCOVERY_CONTEXT_KEY] = DiscoveryContext(
        tmp_path / "config.toml", "fixture"
    )
    database = profile / "tldw_chatbook_notes_sync_state.db"
    store = NotesDeviceStateStore(database)
    try:
        store.initialize()
        store.set_setting(
            NotesSyncStoreSetting("cutover_marker", "captured-device-authority")
        )
        adapter = next(
            a for a in recovery_adapters() if a.owner_id == "notes.sync_state"
        )
        items = adapter.discover(config)
        assert {item.path for item in items} == {
            *(
                Path(str(database) + suffix)
                for suffix in ("", "-wal", "-shm", "-journal")
            ),
            profile / "notes_sync_locks",
        }
        assert all(item.status == "intentionally_excluded" for item in items)
        assert adapter.schema_policy() is None
        destination = tmp_path / "copied-authority.db"
        with pytest.raises(ValueError, match="notes_device_state_excluded"):
            adapter.capture(items[0], destination, Event())
        assert not destination.exists()
    finally:
        store.close()


@pytest.mark.parametrize("kind", ["symlink", "directory", "hardlink"])
def test_excluded_notes_device_authority_still_refuses_unsafe_entries(tmp_path, kind):
    from tldw_chatbook.Backup_Recovery.profile_paths import user_data_dir
    from tldw_chatbook.Notes.recovery import recovery_adapters

    data = tmp_path / "data"
    data.mkdir(mode=0o700)
    config = {"paths": {"data_dir": str(data)}, "general": {"users_name": "fixture"}}
    profile = user_data_dir(config)
    profile.mkdir(mode=0o700)
    config[DISCOVERY_CONTEXT_KEY] = DiscoveryContext(
        tmp_path / "config.toml", "fixture"
    )
    database = profile / "tldw_chatbook_notes_sync_state.db"
    outside = tmp_path / "outside.db"
    outside.write_bytes(b"keep")
    if kind == "symlink":
        database.symlink_to(outside)
    elif kind == "hardlink":
        os.link(outside, database)
    else:
        database.mkdir()
    adapter = next(a for a in recovery_adapters() if a.owner_id == "notes.sync_state")
    main = next(item for item in adapter.discover(config) if item.path == database)
    assert main.status not in {"included", "intentionally_excluded", "unused"}
    if kind == "directory":
        # TASK-34100.16.1 drops file metadata only from excluded rows: a
        # wrong-kind path keeps its evidence (inventory gives aliases none).
        assert main.metadata is not None and main.metadata.kind == "directory"
    assert outside.read_bytes() == b"keep"


@pytest.mark.parametrize("previous_version", (9, 10, 15, 16, 17))
def test_workspace_recovery_migrations_preserve_existing_membership(
    tmp_path, monkeypatch, previous_version
):
    import sqlite3
    from threading import Event

    from tldw_chatbook.Backup_Recovery.sqlite_validation import validate_candidate
    from tldw_chatbook.DB.Workspace_DB import WorkspaceDB

    path = tmp_path / f"workspaces-v{previous_version}.sqlite"
    with monkeypatch.context() as historical:
        for version in range(previous_version, WorkspaceDB._CURRENT_SCHEMA_VERSION):
            historical.setattr(
                WorkspaceDB, f"_migrate_v{version}_to_v{version + 1}", lambda self: None
            )
        db = WorkspaceDB(path)
        try:
            assert db.get_schema_version() == previous_version
            with db.transaction() as connection:
                connection.execute(
                    "INSERT INTO workspace_records "
                    "(workspace_id,name,authority,sync_status,archived,created_at,updated_at,assistant_defaults_explicit_none) "
                    "VALUES ('retained','Retained','local-only','not-configured',1,?,?,1)",
                    ("2026-09-20T12:00:00+00:00", "2026-09-20T12:00:00+00:00"),
                )
                connection.execute(
                    "INSERT INTO workspace_memberships "
                    "(membership_id,workspace_id,item_type,item_id,role,transfer_policy,created_at) "
                    "VALUES ('link','retained','chatbook','1','output','copy',?)",
                    ("2026-09-20T12:00:00+00:00",),
                )
                if previous_version == 17:
                    connection.execute(
                        "UPDATE workspace_memberships SET metadata_json=?, updated_at=?",
                        ('{"research_generation":{}}', "2026-09-20T12:00:00+00:00"),
                    )
        finally:
            db.close()
    adapter = operational_adapter("workspaces")
    assert adapter.validate(path) == ()
    assert validate_candidate(adapter, path, Event(), migrate=True) == ()
    with sqlite3.connect(path) as connection:
        assert connection.execute(
            "SELECT MAX(version) FROM schema_version"
        ).fetchone() == (WorkspaceDB._CURRENT_SCHEMA_VERSION,)
        assert connection.execute(
            "SELECT archived,archived_at,archive_revision,assistant_defaults_explicit_none "
            "FROM workspace_records WHERE workspace_id='retained'"
        ).fetchone() == (1, None, 0, 1)
        assert connection.execute(
            "SELECT item_id, metadata_json, updated_at FROM workspace_memberships"
        ).fetchall() == [
            ("1", '{"research_generation":{}}', "2026-09-20T12:00:00+00:00")
            if previous_version == 17
            else ("1", None, None)
        ]
        assert connection.execute(
            "SELECT COUNT(*) FROM research_copy_items"
        ).fetchone() == (0,)
    assert adapter.validate(path) == ()


def test_frozen_v8_workspace_backup_keeps_existing_recovery_boundary(
    tmp_path, monkeypatch
):
    from threading import Event

    from tldw_chatbook.Backup_Recovery.sqlite_validation import validate_candidate
    from tldw_chatbook.DB.Workspace_DB import WorkspaceDB

    path = tmp_path / "workspaces-v8.sqlite"
    with monkeypatch.context() as historical:
        for version in range(8, WorkspaceDB._CURRENT_SCHEMA_VERSION):
            historical.setattr(
                WorkspaceDB, f"_migrate_v{version}_to_v{version + 1}", lambda self: None
            )
        db = WorkspaceDB(path)
        assert db.get_schema_version() == 8
        db.close()
    adapter = operational_adapter("workspaces")
    assert adapter.validate(path) == ()
    # Binding-authority recovery migration was not declared by ADR-241;
    # chronology must not grant it implicitly or rewrite this frozen catalog.
    before = path.read_bytes()
    assert validate_candidate(adapter, path, Event(), migrate=True) == (
        "unsupported_schema_migration",
    )
    assert path.read_bytes() == before
    upgraded = WorkspaceDB(path)
    assert upgraded.get_schema_version() == WorkspaceDB._CURRENT_SCHEMA_VERSION
    upgraded.close()
    assert adapter.validate(path) == ()
