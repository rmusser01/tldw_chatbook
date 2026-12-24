"""Final capture must use the source mappings reviewed by the user."""

import pytest

from tldw_chatbook.Backup_Recovery.capture import compare_scope
from tldw_chatbook.Backup_Recovery.models import Inventory, StorageItem


def test_manifest_accepts_payload_staged_with_windows_path_spelling(tmp_path):
    from pathlib import Path, PureWindowsPath
    from threading import Event

    from tldw_chatbook.Backup_Recovery.capture import _manifest_for
    from tldw_chatbook.Backup_Recovery.limits import ArchiveLimits

    class WindowsSpelling(type(Path())):
        def relative_to(self, *other, **kwargs):
            return PureWindowsPath(super().relative_to(*other, **kwargs))

    source = tmp_path / "source"
    source.write_bytes(b"synthetic payload")
    source.chmod(0o600)
    (tmp_path / "payload").mkdir()
    staged = WindowsSpelling(tmp_path / "payload" / "content")
    staged.write_bytes(source.read_bytes())
    item = StorageItem("config", "profile:test:config", source, "included", ())
    result = _manifest_for(
        Inventory((item,), True, "scope", ()),
        [(item, staged)],
        {},
        {
            "root": tmp_path,
            "versions": {},
            "cancel": Event(),
            "limits": ArchiveLimits(),
            "mode": "exclude",
            "encrypted": False,
        },
        (),
    )
    assert json.loads(result)["files"][0]["payload"] == "payload/content"


def test_capacity_sums_requirements_on_same_actual_volume(tmp_path, monkeypatch):
    import shutil
    from types import SimpleNamespace

    from tldw_chatbook.Backup_Recovery import space

    monkeypatch.setattr(
        shutil, "disk_usage", lambda _: SimpleNamespace(free=space._MARGIN + 100)
    )
    space.require_capacity({tmp_path / "capture": 60})
    with pytest.raises(ValueError, match="insufficient_space"):
        space.require_capacity({tmp_path / "capture": 60, tmp_path / "output": 60})


def test_changed_source_mapping_invalidates_preview(tmp_path):
    old = Inventory(
        (StorageItem("db", "main", tmp_path / "old", "included", ()),),
        True,
        "old-scope",
        (),
    )
    new = Inventory(
        (StorageItem("db", "main", tmp_path / "new", "included", ()),),
        True,
        "new-scope",
        (),
    )
    assert "scope_changed" in compare_scope(old, new)


def test_growth_within_reviewed_owner_scope_does_not_change_mapping(tmp_path):
    old = Inventory((), True, "scope", ())
    grown = Inventory(
        (StorageItem("assets", "new", tmp_path / "new", "included", ()),),
        True,
        "scope",
        (),
    )
    assert compare_scope(old, grown) == ()


import json
from threading import Event


def test_real_config_capture_is_sanitized_and_source_is_unchanged(
    tmp_path, monkeypatch
):
    from Tests.Backup_Recovery.test_core_owners import application_authority
    from tldw_chatbook.Backup_Recovery import capture as module
    from tldw_chatbook.Backup_Recovery import owner_registry
    from tldw_chatbook.Backup_Recovery.config_adapter import config_adapter
    from tldw_chatbook.Backup_Recovery.inventory import classify_entries

    source = tmp_path / "config.toml"
    source.write_text('[API]\nopenai_api_key="synthetic-source-secret"\n')
    source.chmod(0o600)
    before = source.read_bytes()
    item = StorageItem("config", "profile:test:config", source, "included", ())
    final = classify_entries((item,))
    assert final.complete
    monkeypatch.setattr(
        module, "discover", lambda *args, **kwargs: final, raising=False
    )
    monkeypatch.setattr(owner_registry, "_adapters", {"config": config_adapter()})
    authority = application_authority(tmp_path, source, monkeypatch)
    with authority.maintenance(("core", "bootstrap.unbound"), 1) as session:
        result = module._capture_under_maintenance(
            session,
            (source,),
            final.scope_digest,
            tmp_path / "new.tldw-backup.zip",
            options={"staging_parent": tmp_path},
            cancel=Event(),
        )
    assert source.read_bytes() == before
    doc = json.loads(result.manifest_bytes)
    assert len(doc["files"]) == 1
    assert (
        b"synthetic-source-secret"
        not in (result.root / doc["files"][0]["payload"]).read_bytes()
    )
    assert result.inventory.items[0].path == source


def test_real_discover_asset_growth_preserves_reviewed_scope(tmp_path):
    from Tests.Backup_Recovery.test_inventory import config_file
    from tldw_chatbook.Backup_Recovery.inventory import discover
    from tldw_chatbook.Backup_Recovery.models import DiscoverySelections

    source = config_file(tmp_path)
    external = tmp_path / "external"
    external.mkdir()
    (external / "first.txt").write_text("first")
    selections = DiscoverySelections(external_roots=(external,))
    before = discover((source,), selections=selections)
    (external / "second.txt").write_text("growth")
    after = discover((source,), selections=selections)
    assert len(after.items) > len(before.items)
    assert after.scope_digest == before.scope_digest


@pytest.mark.parametrize(
    "change", ["root", "alias", "exclusion", "unknown", "missing_config"]
)
def test_real_discover_authority_changes_invalidate_scope(tmp_path, change):
    from Tests.Backup_Recovery.test_inventory import config_file
    from tldw_chatbook.Backup_Recovery.inventory import discover
    from tldw_chatbook.Backup_Recovery.models import DiscoverySelections

    source = config_file(tmp_path)
    external = tmp_path / "external"
    external.mkdir()
    (external / "first.txt").write_text("first")
    selections = DiscoverySelections(external_roots=(external,))
    before = discover((source,), selections=selections)
    if change == "root":
        other = tmp_path / "other"
        other.mkdir()
        selections = DiscoverySelections(external_roots=(other,))
    elif change == "alias":
        (external / "second.txt").hardlink_to(external / "first.txt")
    elif change == "exclusion":
        selections = DiscoverySelections()
    elif change == "unknown":
        root = tmp_path / "data/Ada"
        root.mkdir(parents=True, exist_ok=True)
        (root / "unknown.durable").write_text("new owner")
    else:
        source.unlink()
    assert (
        discover((source,), selections=selections).scope_digest != before.scope_digest
    )


@pytest.fixture
def native_config_capture(tmp_path, monkeypatch):
    from Tests.Backup_Recovery.test_core_owners import application_authority
    from tldw_chatbook.Backup_Recovery import capture as module
    from tldw_chatbook.Backup_Recovery import owner_registry
    from tldw_chatbook.Backup_Recovery.config_adapter import config_adapter
    from tldw_chatbook.Backup_Recovery.inventory import classify_entries

    source = tmp_path / "source"
    source.mkdir(mode=0o700)
    config = source / "config.toml"
    config.write_text('[general]\nusers_name="fixture"\n')
    config.chmod(0o600)
    item = StorageItem("config", "profile:test:config", config, "included", ())
    state = [classify_entries((item,))]
    monkeypatch.setattr(module, "discover", lambda *args, **kwargs: state[0])
    monkeypatch.setattr(owner_registry, "_adapters", {"config": config_adapter()})
    authority = application_authority(tmp_path, source, monkeypatch)
    return module, authority, state, config


def _capture_capacity_witness(module, monkeypatch, prefix, *, refuse=False):
    """Check that adding a payload never re-stats earlier captured payloads."""
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    from tldw_chatbook.Backup_Recovery import space

    native_os, capacity = module.os, space.require_capacity
    stat = native_os.stat
    counts, previous, checkpoints = {}, {}, []

    def observed(path, *args, **kwargs):
        result = stat(path, *args, **kwargs)
        if isinstance(path, (str, Path)):
            path = Path(path)
            if path.parent.name == "payload" and path.parent.parent.name.startswith(
                prefix
            ):
                counts[path] = counts.get(path, 0) + 1
        return result

    def checked(requirements):
        # SQLite snapshot preparation also checks this root's capacity. Observe
        # only the capture module's per-payload accounting checkpoints.
        roots = (
            [path for path in requirements if Path(path).name.startswith(prefix)]
            if sys._getframe(1).f_globals is vars(module)
            else []
        )
        if roots:
            assert len(roots) == 1
            assert all(counts[path] == count for path, count in previous.items())
            assert requirements[roots[0]] == sum(stat(path).st_size for path in counts)
            checkpoints.append(requirements[roots[0]])
            if refuse and len(checkpoints) == 2:
                monkeypatch.setattr(
                    space.shutil,
                    "disk_usage",
                    lambda _: SimpleNamespace(free=space._MARGIN),
                )
        capacity(requirements)
        if roots:
            previous.update(counts)

    class ObservedOS:
        def __getattr__(self, name):
            return observed if name == "stat" else getattr(native_os, name)

    # Keep the native os.stat callable's capability identity intact for SQLite.
    monkeypatch.setattr(module, "os", ObservedOS())
    monkeypatch.setattr(space, "require_capacity", checked)
    return checkpoints


@pytest.mark.parametrize("refuse", [False, True])
def test_capture_accounts_each_payload_once_and_checks_remaining_capacity(
    tmp_path, native_config_capture, monkeypatch, refuse
):
    from contextlib import nullcontext

    from tldw_chatbook.Backup_Recovery.inventory import classify_entries

    module, authority, state, config = native_config_capture
    items = list(state[0].items)
    for number in range(2):
        sibling = config.parent / f"config-{number}.toml"
        sibling.write_bytes(config.read_bytes())
        sibling.chmod(0o600)
        items.append(
            StorageItem(
                "config", f"profile:test-{number}:config", sibling, "included", ()
            )
        )
    state[0] = classify_entries(tuple(items))
    checkpoints = _capture_capacity_witness(
        module, monkeypatch, "capture-", refuse=refuse
    )
    with (
        authority.maintenance(("core", "bootstrap.unbound"), 1) as session,
        pytest.raises(ValueError, match="insufficient_space")
        if refuse
        else nullcontext(),
    ):
        module._capture_under_maintenance(
            session,
            (config,),
            state[0].scope_digest,
            tmp_path / "backup.zip",
            options={"staging_parent": tmp_path},
            cancel=Event(),
        )
    assert len(checkpoints) == (2 if refuse else 3)


@pytest.mark.parametrize("after_credentials", [False, True])
def test_capture_refuses_actual_payload_growth_before_and_after_credentials(
    tmp_path, native_config_capture, monkeypatch, after_credentials
):
    from tldw_chatbook.Backup_Recovery import credentials, owner_registry

    module, authority, state, config = native_config_capture
    original_bytes = config.read_bytes()
    if after_credentials:
        original = credentials.process_credentials

        def grow(stage, inventory, **kwargs):
            result = original(stage, inventory, **kwargs)
            inventory.items[0].path.write_bytes(original_bytes + b"# growth\n" * 100)
            return result

        monkeypatch.setattr(credentials, "process_credentials", grow)
    else:
        adapter = owner_registry._adapters["config"]
        original = adapter.capture

        def grow(item, destination, cancel):
            original(item, destination, cancel)
            destination.write_bytes(original_bytes + b"# growth\n" * 100)

        monkeypatch.setattr(adapter, "capture", grow)
    with (
        authority.maintenance(("core", "bootstrap.unbound"), 1) as session,
        pytest.raises(module.CaptureReviewRequired) as error,
    ):
        module._capture_under_maintenance(
            session,
            (config,),
            state[0].scope_digest,
            tmp_path / "backup.zip",
            options={
                "staging_parent": tmp_path,
                "byte_budget": len(original_bytes) + 1,
            },
            cancel=Event(),
        )
    assert error.value.issues == ("capture_budget_changed",)
    assert config.read_bytes() == original_bytes
    assert not list(tmp_path.glob("capture-*"))


@pytest.mark.parametrize("failure", ["scope", "budget", "cancel", "dependency"])
def test_native_capture_refuses_changed_or_unavailable_boundary(
    tmp_path, native_config_capture, failure
):
    from dataclasses import replace

    module, authority, state, config = native_config_capture
    approved = state[0].scope_digest
    cancel = Event()
    options = {"staging_parent": tmp_path}
    if failure == "scope":
        approved = "stale"
    elif failure == "budget":
        options["byte_budget"] = 1
    elif failure == "cancel":
        cancel.set()
    else:
        state[0] = replace(state[0], complete=False, issues=("dependency_unavailable",))
    with (
        authority.maintenance(("core", "bootstrap.unbound"), 1) as session,
        pytest.raises((ValueError, InterruptedError)),
    ):
        module._capture_under_maintenance(
            session,
            (config,),
            approved,
            tmp_path / "new.tldw-backup.zip",
            options=options,
            cancel=cancel,
        )
    assert not list(tmp_path.glob("capture-*"))


def test_explicit_partial_keeps_coverage_incomplete(tmp_path, native_config_capture):
    from tldw_chatbook.Backup_Recovery.inventory import classify_entries

    module, authority, state, config = native_config_capture
    unknown = StorageItem("unknown", "profile:test:unknown", None, "unsupported", ())
    state[0] = classify_entries((*state[0].items, unknown))
    with authority.maintenance(("core", "bootstrap.unbound"), 1) as session:
        result = module._capture_under_maintenance(
            session,
            (config,),
            state[0].scope_digest,
            tmp_path / "new.tldw-backup.zip",
            options={"staging_parent": tmp_path, "allow_partial": True},
            cancel=Event(),
        )
    assert not result.inventory.complete
    doc = json.loads(result.manifest_bytes)
    assert doc["consistency"] == "partial"
    assert {"logical_id": unknown.logical_id, "reason": "unsupported"} in doc[
        "exclusions"
    ]


def test_native_shared_source_has_distinct_payloads_and_complete_group(
    tmp_path, native_config_capture, monkeypatch
):
    from dataclasses import replace

    from tldw_chatbook.Backup_Recovery.config_adapter import _Config
    from tldw_chatbook.Backup_Recovery.inventory import classify_entries

    module, authority, state, config = native_config_capture
    first = replace(state[0].items[0], shared_group="shared-config")
    second = replace(first, logical_id="profile:other:config")
    state[0] = classify_entries((first, second))
    calls = []
    original = _Config.capture

    def capture(self, item, target, cancel):
        calls.append(item.logical_id)
        return original(self, item, target, cancel)

    monkeypatch.setattr(_Config, "capture", capture)
    with authority.maintenance(("core", "bootstrap.unbound"), 1) as session:
        result = module._capture_under_maintenance(
            session,
            (config,),
            state[0].scope_digest,
            tmp_path / "new.tldw-backup.zip",
            options={"staging_parent": tmp_path},
            cancel=Event(),
        )
    doc = json.loads(result.manifest_bytes)
    assert calls == [first.logical_id]
    assert len({item["payload"] for item in doc["files"]}) == 2
    assert len({item["sha256"] for item in doc["files"]}) == 1
    assert any(
        set(group["members"]) == {first.logical_id, second.logical_id}
        and group["complete"]
        for group in doc["dependency_groups"]
    )


def test_native_sqlite_capture_records_observed_schema_and_preserves_source(
    tmp_path, native_config_capture, monkeypatch
):
    from Tests.Backup_Recovery.test_sqlite_validation import research_candidate
    from tldw_chatbook.Backup_Recovery import owner_registry
    from tldw_chatbook.Backup_Recovery.inventory import classify_entries

    module, authority, state, config = native_config_capture
    owner, source = research_candidate(config.parent)
    source.chmod(0o600)
    before = source.read_bytes()
    item = StorageItem(
        owner.owner_id, "profile:test:" + owner.owner_id, source, "included", ()
    )
    state[0] = classify_entries((item,))
    monkeypatch.setattr(owner_registry, "_adapters", {owner.owner_id: owner})
    with authority.maintenance(("core", "bootstrap.unbound"), 1) as session:
        result = module._capture_under_maintenance(
            session,
            (config,),
            state[0].scope_digest,
            tmp_path / "new.tldw-backup.zip",
            options={"staging_parent": tmp_path},
            cancel=Event(),
        )
    doc = json.loads(result.manifest_bytes)
    assert doc["owners"][0]["schema_version"] == 0
    assert source.read_bytes() == before


def test_native_encrypted_capture_material_remains_available(
    tmp_path, native_config_capture, monkeypatch
):
    from types import SimpleNamespace

    from Tests.RuntimePolicy.test_server_credentials import FakeKeyring
    from tldw_chatbook.Backup_Recovery import credentials

    store = SimpleNamespace(_keyring=FakeKeyring())
    monkeypatch.setattr(credentials, "_credential_store", lambda: store)
    module, authority, state, config = native_config_capture
    with authority.maintenance(("core", "bootstrap.unbound"), 1) as session:
        result = module._capture_under_maintenance(
            session,
            (config,),
            state[0].scope_digest,
            tmp_path / "new.tldw-backup",
            options={
                "staging_parent": tmp_path,
                "credential_mode": "include",
                "encrypted": True,
            },
            cancel=Event(),
        )
    doc = json.loads(result.manifest_bytes)
    material = next(
        item for item in doc["files"] if item["owner_id"] == "recovery.credentials"
    )
    assert (result.root / material["payload"]).read_bytes() == (
        result.root / "credential-recovery.json"
    ).read_bytes()


@pytest.mark.parametrize("acknowledged", [(), ("credential_missing:not-listed-now",)])
def test_unused_password_slots_leave_an_encrypted_backup_complete(
    tmp_path, native_config_capture, monkeypatch, acknowledged
):
    """The shipped config names a server and image services before any is set up.

    A script that still acknowledges the slots listed earlier is not refused.
    """
    from Tests.RuntimePolicy.test_server_credentials import FakeKeyring
    from tldw_chatbook.Backup_Recovery import credentials
    from tldw_chatbook.config import CONFIG_TOML_CONTENT
    from tldw_chatbook.runtime_policy.server_credentials import (
        KeyringServerCredentialStore,
    )

    store = KeyringServerCredentialStore(keyring_backend=FakeKeyring())
    monkeypatch.setattr(credentials, "_credential_store", lambda: store)
    module, authority, state, config = native_config_capture
    config.write_text(CONFIG_TOML_CONTENT, encoding="utf-8")
    with authority.maintenance(("core", "bootstrap.unbound"), 1) as session:
        result = module._capture_under_maintenance(
            session,
            (config,),
            state[0].scope_digest,
            tmp_path / "new.tldw-backup",
            options={
                "staging_parent": tmp_path,
                "credential_mode": "include",
                "encrypted": True,
                "acknowledged_credential_issues": acknowledged,
            },
            cancel=Event(),
        )
    assert result.inventory.complete
    assert json.loads(result.manifest_bytes)["consistency"] == "coherent"


@pytest.mark.parametrize(
    "readable, omitted, consistency",
    [(True, False, "coherent"), (False, False, "partial"), (True, True, "partial")],
)
def test_manual_credential_readiness_is_separate_from_snapshot_consistency(
    tmp_path, native_config_capture, monkeypatch, readable, omitted, consistency
):
    from types import SimpleNamespace

    from Tests.RuntimePolicy.test_server_credentials import FakeKeyring
    from tldw_chatbook.Backup_Recovery import credentials
    from tldw_chatbook.Backup_Recovery.capture import CaptureReviewRequired
    from tldw_chatbook.Backup_Recovery.inventory import classify_entries

    def locked(*_args):
        raise RuntimeError("synthetic-locked-keyring")

    backend = FakeKeyring()
    backend.set_password("tldw_chatbook_videogen", "minimax", "synthetic-manual")
    if not readable:
        monkeypatch.setattr(backend, "get_password", locked)
    monkeypatch.setattr(
        credentials, "_credential_store", lambda: SimpleNamespace(_keyring=backend)
    )
    module, authority, state, config = native_config_capture
    config.write_text(
        '[general]\nusers_name="fixture"\n[video_generation]\nminimax="configured"\n'
    )
    if omitted:
        state[0] = classify_entries(
            (
                *state[0].items,
                StorageItem("unknown", "unknown", None, "unsupported", ()),
            )
        )
    options = {
        "staging_parent": tmp_path,
        "credential_mode": "include",
        "encrypted": True,
        "allow_partial": omitted,
    }
    with authority.maintenance(("core", "bootstrap.unbound"), 1) as session:
        with pytest.raises(CaptureReviewRequired) as review:
            module._capture_under_maintenance(
                session,
                (config,),
                state[0].scope_digest,
                tmp_path / "new.tldw-backup",
                options=options,
                cancel=Event(),
            )
        # Acknowledging all but one is not enough.
        options["acknowledged_credential_issues"] = review.value.issues[1:]
        with pytest.raises(CaptureReviewRequired) as partly_reviewed:
            module._capture_under_maintenance(
                session,
                (config,),
                state[0].scope_digest,
                tmp_path / "new.tldw-backup",
                options=options,
                cancel=Event(),
            )
        assert partly_reviewed.value.issues == review.value.issues
        options["acknowledged_credential_issues"] = review.value.issues
        result = module._capture_under_maintenance(
            session,
            (config,),
            state[0].scope_digest,
            tmp_path / "new.tldw-backup",
            options=options,
            cancel=Event(),
        )
    document = json.loads(result.manifest_bytes)
    assert not result.inventory.complete
    assert set(review.value.issues) <= set(document["report"]["lines"])
    assert document["consistency"] == consistency


def test_capture_options_reject_unknown_before_source_work():
    from tldw_chatbook.Backup_Recovery.capture import _capture_options

    with pytest.raises(ValueError, match="unknown_capture_option"):
        _capture_options({"unreviewed": True})


def test_capture_options_preserve_original_selection_contract(tmp_path):
    from tldw_chatbook.Backup_Recovery.capture import _capture_options
    from tldw_chatbook.Backup_Recovery.limits import ArchiveLimits

    limits = ArchiveLimits(expanded_bytes=100)
    original = {
        "external_roots": (tmp_path,),
        "model_ids": ("model",),
        "temporary_media": True,
        "diagnostics": True,
        "allow_partial": True,
        "limits": limits,
        "byte_budget": 50,
    }
    settings, selections, actual_limits, budget = _capture_options(original)
    original["allow_partial"] = False
    assert settings["allow_partial"] is True
    assert settings["credential_mode"] == "exclude"
    assert settings["encrypted"] is False
    assert selections.external_roots == (tmp_path,)
    assert selections.model_ids == ("model",)
    assert selections.temporary_media and selections.diagnostics
    assert actual_limits is limits and budget == 50


@pytest.fixture
def discovered_sqlite_source(tmp_path, monkeypatch):
    from Tests.Backup_Recovery.test_inventory import config_file
    from Tests.Backup_Recovery.test_sqlite_validation import research_candidate
    from tldw_chatbook.Backup_Recovery import owner_registry

    root = tmp_path / "data" / "Ada"
    root.mkdir(parents=True)
    owner, source = research_candidate(root)
    config = config_file(tmp_path, extra=f'[database]\nresearch_db_path="{source}"\n')
    monkeypatch.setattr(owner_registry, "_adapters", {owner.owner_id: owner})
    return config, source


def test_real_sqlite_wal_appearance_is_stable_excluded_scope(discovered_sqlite_source):
    import sqlite3
    from contextlib import closing

    from tldw_chatbook.Backup_Recovery.inventory import discover

    config, source = discovered_sqlite_source
    before = discover((config,))
    with closing(sqlite3.connect(source)) as connection:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("UPDATE research_runs SET query='ordinary growth'")
        connection.commit()
        after = discover((config,))
        sidecars = [item for item in after.items if item.owner == "sqlite.transient"]
        assert {str(item.path) for item in sidecars} == {
            str(source) + "-wal",
            str(source) + "-shm",
        }
        assert all(item.status == "intentionally_excluded" for item in sidecars)
        assert after.scope_digest == before.scope_digest


@pytest.mark.parametrize("kind", ["lookalike", "symlink", "hardlink", "directory"])
def test_unowned_or_unsafe_sqlite_sidecars_block_capture(
    discovered_sqlite_source, kind
):
    from tldw_chatbook.Backup_Recovery.inventory import discover

    config, source = discovered_sqlite_source
    before = discover((config,))
    path = source.with_name(source.name + "-wal")
    if kind == "lookalike":
        path = source.parent / "unowned.db-wal"
        path.write_bytes(b"unowned")
    elif kind == "symlink":
        path.symlink_to(config)
    elif kind == "hardlink":
        path.hardlink_to(config)
    else:
        path.mkdir()
    after = discover((config,))
    assert any(
        item.path == path and item.status == "unsupported" for item in after.items
    )
    assert after.scope_digest != before.scope_digest


def test_agent_runs_execution_lock_is_local_and_unsafe_aliases_are_blocked(tmp_path):
    from tldw_chatbook.Backup_Recovery.inventory import _sqlite_sidecars
    from tldw_chatbook.Backup_Recovery.models import StorageItem
    from tldw_chatbook.Backup_Recovery.sqlite_adapters import recovery_adapters
    from tldw_chatbook.DB.console_execution_owner import ConsoleExecutionOwner

    main = tmp_path / "agent_runs.db"
    main.touch(mode=0o600)
    item = StorageItem("db.agent_runs", "runs", main, "included", ())
    lock = main.with_name(".agent_runs.db.execution.lock")

    def recorded():
        rows = _sqlite_sidecars((item,), recovery_adapters())
        control, = (row for row in rows if row.path == lock)
        return control

    before = recorded()
    with ConsoleExecutionOwner.acquire(main):
        assert recorded() == before
    assert before.owner == "recovery.control"
    assert before.status == "intentionally_excluded"
    assert before.dependencies == ("runs",)
    legacy = StorageItem(
        "db.agent_runs",
        "profile:test:db.agent_runs:legacy-mobile-execution-lock",
        lock,
        "intentionally_excluded",
        (),
    )
    assert not any(
        row.path == lock for row in _sqlite_sidecars((item, legacy), recovery_adapters())
    )
    retained = lock.with_name("retained-execution-lock")
    lock.rename(retained)
    lock.symlink_to(retained)
    assert recorded().status == "unsupported"
    assert retained.is_file()


@pytest.mark.parametrize("kind", ["empty", "content", "symlink", "absent"])
def test_execution_lock_left_without_its_run_store_is_not_unknown_data(tmp_path, kind):
    """The lock is never unlinked, so it outlives a deleted or rolled-back store."""
    from tldw_chatbook.Backup_Recovery.inventory import _sqlite_sidecars
    from tldw_chatbook.Backup_Recovery.models import StorageItem
    from tldw_chatbook.Backup_Recovery.sqlite_adapters import recovery_adapters
    from tldw_chatbook.DB.console_execution_owner import ConsoleExecutionOwner

    main = tmp_path / "agent_runs.db"
    lock = main.with_name(".agent_runs.db.execution.lock")
    if kind != "absent":
        with ConsoleExecutionOwner.acquire(main):
            pass
        assert lock.is_file() and not main.exists()
    if kind == "content":
        lock.write_bytes(b"not a lock")
    elif kind == "symlink":
        lock.rename(tmp_path / "retained")
        lock.symlink_to(tmp_path / "retained")
    item = StorageItem("db.agent_runs", "runs", main, "missing_required", ())
    rows = _sqlite_sidecars((item,), recovery_adapters())
    expected = {
        "empty": ["intentionally_excluded"],
        "content": ["unsupported"],
        "symlink": ["unsupported"],
        "absent": [],
    }[kind]
    assert [row.status for row in rows] == expected
    assert all((row.path, row.owner) == (lock, "recovery.control") for row in rows)


def test_mixed_recovered_owner_does_not_claim_payload_sidecars(tmp_path):
    from tldw_chatbook.Backup_Recovery.inventory import _sqlite_sidecars
    from tldw_chatbook.Backup_Recovery.recovered_media import recovery_adapters

    payload = tmp_path / "asset.payload"
    payload.write_bytes(b"retained media")
    item = StorageItem(
        "recovered.media", "profile:test:recovered.media:asset", payload, "included", ()
    )
    assert _sqlite_sidecars((item,), recovery_adapters()) == ()


def _private_root(tmp_path):
    import os

    # `pinned_directory` opens every component O_NOFOLLOW, and /var is a
    # symlink on macOS, so the root must already be resolved.
    root = tmp_path.resolve()
    os.chmod(root, 0o700)
    return root


def test_chunked_copy_resolves_its_volume_once_not_once_per_chunk(tmp_path):
    """Restore staging paid a full path walk per 64 KiB chunk.

    Tier-2 review S25 (measured): `require_capacity` calls `_volume`, which
    enters `pinned_directory` and opens EVERY path component from `/` with
    O_RDONLY|O_DIRECTORY|O_NOFOLLOW and fstats each, before the
    `shutil.disk_usage` it exists to guard -- 51-89x that call's cost. Both
    `staging._copy` and the payload-extraction loop did it once per chunk, so a
    20 GiB restore paid ~27 s of pure re-walking on the wall-clock path the
    user watches. A destination held open for writing cannot change volume
    mid-copy. The per-chunk free-space CHECK is kept; only the resolution is
    hoisted.
    """
    import os
    import threading

    from tldw_chatbook.Backup_Recovery import native_files, space, staging

    root = _private_root(tmp_path)
    source = root / "src.bin"
    source.write_bytes(b"x" * (64 * 1024 * 40 + 7))  # 41 chunks
    os.chmod(source, 0o600)
    destination_dir = root / "out"
    native_files.create_private_directory(destination_dir)

    calls = {"n": 0}
    original = space.pinned_directory

    def counting(path):
        calls["n"] += 1
        return original(path)

    space.pinned_directory = counting
    try:
        total, _digest = staging._copy(
            source, destination_dir / "copy.bin", threading.Event()
        )
    finally:
        space.pinned_directory = original

    assert total == source.stat().st_size
    # One for the source pin, one for the destination volume. Never 41.
    assert calls["n"] <= 3, f"{calls['n']} path walks for 41 chunks"


def test_held_capacity_still_refuses_a_volume_that_fills_mid_copy(tmp_path):
    """Hoisting the resolution must not weaken the check itself."""
    import shutil
    from types import SimpleNamespace

    from tldw_chatbook.Backup_Recovery import space

    check = space.held_capacity(_private_root(tmp_path))

    free = {"value": space._MARGIN + 100}
    original = shutil.disk_usage
    shutil.disk_usage = lambda _: SimpleNamespace(free=free["value"])
    try:
        check(60)
        free["value"] = space._MARGIN + 10
        with pytest.raises(ValueError, match="insufficient_space"):
            check(60)
        with pytest.raises(ValueError, match="invalid_capacity_requirement"):
            check(-1)
    finally:
        shutil.disk_usage = original


def test_held_capacity_refuses_an_ancestor_that_is_no_longer_the_pinned_one(tmp_path):
    """Qodo #2811.9: a cached pathname is not a binding to a filesystem.

    ``held_capacity`` resolves the destination's volume once and then closes
    the pinned descriptor, keeping only the ancestor's NAME for the per-chunk
    ``shutil.disk_usage``. Rename that ancestor away and stand a different
    directory in its place and the loop measures the impostor's free space
    while the caller's still-open destination descriptor writes to the
    original filesystem -- a restore can then exhaust the real volume with
    every check reporting room. The identity the pin established must be
    re-proved, not assumed.
    """
    import os

    from tldw_chatbook.Backup_Recovery import native_files, space

    root = _private_root(tmp_path)
    destination = root / "out"
    native_files.create_private_directory(destination)

    check = space.held_capacity(destination)
    check(0)  # Same directory, plenty of room: no complaint.

    os.rename(destination, root / "moved")
    native_files.create_private_directory(destination)  # Same name, new inode.

    with pytest.raises(ValueError, match="capacity_volume_unavailable"):
        check(0)


def test_legacy_mobile_capture_preserves_wal_and_referenced_artifact(
    tmp_path, monkeypatch
):
    import sqlite3
    from contextlib import closing
    from pathlib import Path

    from Tests.Backup_Recovery.mobile_consolidation_fixture import seed_legacy_mobile
    from Tests.Backup_Recovery.test_core_owners import application_authority
    from tldw_chatbook.Backup_Recovery.mobile_consolidation import mobile_inventory
    from tldw_chatbook.Backup_Recovery.models import (
        DISCOVERY_CONTEXT_KEY,
        DiscoveryContext,
    )
    from tldw_chatbook.Backup_Recovery.owner_registry import install_adapters
    from tldw_chatbook.Backup_Recovery.sqlite_validation import validate_candidate
    from tldw_chatbook.Backup_Recovery.storage_admission import _preview_reads

    root = tmp_path / "source"
    source = root / "user" / "mobile"
    expected = seed_legacy_mobile(source)
    config_path = root / "selected.toml"
    config_path.write_text(
        f'[general]\nusers_name="user"\n[paths]\ndata_dir="{root}"\n'
    )
    config = {
        "general": {"users_name": "user"},
        "paths": {"data_dir": str(root)},
        DISCOVERY_CONTEXT_KEY: DiscoveryContext(config_path, "test"),
    }
    adapters = {adapter.owner_id: adapter for adapter in install_adapters()}
    stage = tmp_path / "stage"
    stage.mkdir(mode=0o700)
    authority = application_authority(tmp_path, root, monkeypatch)
    with closing(sqlite3.connect(source / "runs.db")) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute(
            "UPDATE agent_runs SET result='committed WAL result' WHERE id=?",
            (expected["child_run_id"],),
        )
        writer.commit()
        before = {
            suffix: Path(str(source / "runs.db") + suffix).read_bytes()
            for suffix in ("", "-wal")
        }
        with _preview_reads():
            items = mobile_inventory(config)
        assert not [
            item
            for item in items
            if item.status in {"unsupported", "unavailable", "missing_required"}
        ]
        selected = [item for item in items if item.status == "included"]
        captured = {}
        with (
            authority.maintenance(("core", "bootstrap.unbound"), 2) as session,
            session.capture_scope(tuple(item.path for item in selected), stage),
        ):
            for index, item in enumerate(selected):
                destination = stage / str(index)
                adapters[item.owner].capture(item, destination, Event())
                captured[item.path] = destination
                if item.path.name in {"chat.db", "workspaces.db", "runs.db"}:
                    assert (
                        validate_candidate(
                            adapters[item.owner],
                            destination,
                            Event(),
                            migrate=False,
                        )
                        == ()
                    )
            chat_item = next(item for item in selected if item.path.name == "chat.db")
            assert (
                adapters[chat_item.owner].validate_dependencies(
                    chat_item,
                    captured[chat_item.path],
                    {item.logical_id: captured[item.path] for item in selected},
                )
                == ()
            )
        assert {
            suffix: Path(str(source / "runs.db") + suffix).read_bytes()
            for suffix in ("", "-wal")
        } == before
        with closing(sqlite3.connect(captured[source / "runs.db"])) as connection:
            assert connection.execute(
                "SELECT result,wake_delivered_at FROM agent_runs WHERE id=?",
                (expected["child_run_id"],),
            ).fetchone() == ("committed WAL result", None)
            assert connection.execute(
                "SELECT state FROM automatic_wake_attempts"
            ).fetchall() == [("prepared",)]
        assert (
            captured[expected["artifact_file"]].read_bytes()
            == expected["artifact_file"].read_bytes()
        )
