"""Restore preparation uses explicit local targets and private candidates."""

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st


def test_replace_requires_independent_target_inventory(tmp_path):
    from tldw_chatbook.Backup_Recovery.archive_models import SealedArchive
    from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore

    archive = SealedArchive(tmp_path / "archive", "digest", b"{}")
    with pytest.raises(ValueError, match="target_unverified"):
        plan_restore(archive, mode="replace", destinations={}, target=None)


import hashlib
import json
import os
import zipfile
from pathlib import Path
from threading import Event
from types import SimpleNamespace

from Tests.Backup_Recovery.path_aliases import create_directory_alias
from tldw_chatbook.Backup_Recovery.archive_reader import acquire
from tldw_chatbook.Backup_Recovery.limits import ArchiveLimits
from tldw_chatbook.Backup_Recovery.models import Inventory, StorageItem


@pytest.fixture
def reviewed_instance_lock(tmp_path, monkeypatch):
    from contextlib import contextmanager

    from tldw_chatbook.Backup_Recovery import archive_reader, restore_plan
    from tldw_chatbook.Backup_Recovery.models import (
        DISCOVERY_CONTEXT_KEY,
        DiscoveryContext,
    )
    from tldw_chatbook.Backup_Recovery.owner_registry import install_adapters

    selector = tmp_path / "config.toml"
    selector.write_text('[general]\nusers_name="Ada"\n')
    selector.chmod(0o600)
    data = tmp_path / "Ada"
    data.mkdir(mode=0o700)
    lock = data / ".instance.lock"
    lock.write_bytes(b"test-only-exclusive-instance-body")
    lock.chmod(0o600)
    context = DiscoveryContext(
        selector, hashlib.sha256(str(selector).encode()).hexdigest()[:24]
    )
    config = {
        "paths": {"data_dir": str(tmp_path)},
        "general": {"users_name": "Ada"},
        DISCOVERY_CONTEXT_KEY: context,
    }
    owners = {row.owner_id: row for row in install_adapters()}
    target = Inventory(
        (
            *owners["config"].discover(config),
            *owners["runtime.instance_lock"].discover(config),
        ),
        True,
        "local",
        (),
    )
    regular = archive_reader._regular

    @contextmanager
    def locked_read(path, **kwargs):
        with regular(path, **kwargs) as stream:
            if path != lock:
                yield stream
            else:

                def read(size):
                    raise PermissionError(13, "test-only-instance-body", str(path))

                yield SimpleNamespace(fileno=stream.fileno, read=read)

    monkeypatch.setattr(archive_reader, "_regular", locked_read)
    native = restore_plan.os
    facade = SimpleNamespace(
        name="nt",
        **{
            name: getattr(native, name)
            for name in ("stat", "fstat", "listdir", "geteuid")
        },
    )
    monkeypatch.setattr(restore_plan, "os", facade)
    return SimpleNamespace(selector=selector, lock=lock, target=target, facade=facade)


@pytest.mark.parametrize("platform_name", ("nt", "posix"))
def test_only_windows_reviewed_instance_lock_is_observed_without_body_read(
    tmp_path, reviewed_instance_lock, platform_name
):
    from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore, recheck_targets

    case = reviewed_instance_lock
    case.facade.name = platform_name
    archive = sealed(tmp_path)
    if platform_name == "posix":
        with pytest.raises(PermissionError):
            plan_restore(
                archive,
                mode="isolated",
                destinations={"root": tmp_path / "new"},
                target=case.target,
            )
    else:
        plan = plan_restore(
            archive,
            mode="isolated",
            destinations={"root": tmp_path / "new"},
            target=case.target,
        )
        recheck_targets(plan)
        assert (case.target.items[1].logical_id, case.lock) in plan.preserve
        assert case.lock.read_bytes() == b"test-only-exclusive-instance-body"


@pytest.mark.parametrize(
    "change",
    (
        "owner",
        "status",
        "root",
        "parent",
        "relative",
        "kind",
        "policy",
        "duplicate",
        "same-id-moved",
        "ordinary",
        "config-owner",
        "config-id",
        "config-path",
        "no-config",
    ),
)
def test_malformed_instance_lock_declarations_keep_the_body_hash(
    reviewed_instance_lock, change
):
    from dataclasses import replace

    from tldw_chatbook.Backup_Recovery.restore_plan import _fingerprint

    case = reviewed_instance_lock
    config, lock = case.target.items
    items = (config, lock)
    if change in {"owner", "status"}:
        lock = replace(
            lock, **{change: "ui.state" if change == "owner" else "included"}
        )
    elif change in {"root", "parent", "relative", "kind", "policy"}:
        field, value = {
            "root": ("root_id", "foreign"),
            "parent": ("parent_id", "foreign"),
            "relative": ("relative_path", "foreign"),
            "kind": ("kind", "directory"),
            "policy": ("policy", "external"),
        }[change]
        lock = replace(lock, metadata=replace(lock.metadata, **{field: value}))
    elif change == "duplicate":
        items += (lock,)
    elif change == "same-id-moved":
        items += (replace(lock, path=lock.path.with_name("moved")),)
    elif change == "ordinary":
        items += (replace(lock, owner="ui.state", logical_id="ordinary"),)
    elif change == "config-owner":
        config = replace(config, owner="ui.state")
    elif change == "config-id":
        config = replace(config, logical_id="profile:foreign:config")
        lock = replace(lock, dependencies=(config.logical_id,))
    elif change == "config-path":
        config = replace(config, path=config.path.with_name("other.toml"))
    elif change == "no-config":
        items = (lock,)
    if len(items) == 2:
        items = (config, lock)
    with pytest.raises(PermissionError):
        _fingerprint((case.lock,), replace(case.target, items=items))


@pytest.mark.parametrize("owner", ("ui.state", "research.local", "wal", "shm"))
def test_windows_ordinary_and_sqlite_files_keep_exact_byte_hashes(
    tmp_path, monkeypatch, reviewed_instance_lock, owner
):
    from tldw_chatbook.Backup_Recovery import restore_plan

    path = tmp_path / (
        ".instance.lock"
        if owner == "ui.state"
        else "main.sqlite" + ("-" + owner if owner in {"wal", "shm"} else "")
    )
    path.write_bytes(b"first")
    row = StorageItem(
        "sqlite.transient" if owner in {"wal", "shm"} else owner,
        "ordinary",
        path,
        "intentionally_excluded" if owner in {"wal", "shm"} else "included",
        ("main",) if owner in {"wal", "shm"} else (),
    )
    items = (row,)
    if owner in {"wal", "shm"}:
        main_path = tmp_path / "main.sqlite"
        main_path.write_bytes(b"main")
        items += (StorageItem("research.local", "main", main_path, "included", ()),)
    target = Inventory(items, True, "local", ())
    first = restore_plan._fingerprint((path,), target)
    original_stat = restore_plan.os.stat
    info = original_stat(path, follow_symlinks=False)
    path.write_bytes(b"other")
    # Equal-length changes still refuse even when native metadata appears stable.
    monkeypatch.setattr(
        restore_plan.os,
        "stat",
        lambda source, **kwargs: (
            info if source == path else original_stat(source, **kwargs)
        ),
    )
    assert restore_plan._fingerprint((path,), target) != first


@pytest.mark.parametrize(
    "change",
    ("identity", "type", "hardlink", "directory_alias", "mode", "mtime", "ancestor"),
)
def test_windows_instance_lock_keeps_native_drift_refusal(
    tmp_path, monkeypatch, reviewed_instance_lock, change
):
    from tldw_chatbook.Backup_Recovery.restore_plan import (
        _fingerprint,
        _paths,
        plan_restore,
        recheck_targets,
    )

    case = reviewed_instance_lock
    plan = plan_restore(
        sealed(tmp_path),
        mode="isolated",
        destinations={"root": tmp_path / "new"},
        target=case.target,
    )
    if change in {"identity", "type"}:
        saved = case.lock.with_name("saved")
        case.lock.rename(saved)
        if change == "identity":
            case.lock.write_bytes(saved.read_bytes())
        else:
            case.lock.mkdir()
    elif change == "directory_alias":
        alias_target = case.lock.with_name("alias-target")
        alias_target.mkdir()
        saved = alias_target / "saved"
        case.lock.rename(saved)
        original = saved.read_bytes()
        create_directory_alias(case.lock, alias_target)
    elif change == "hardlink":
        os.link(case.lock, case.lock.with_name("alias"))
    elif change == "mode":
        original_stat = case.facade.stat
        original_fstat = case.facade.fstat
        info = original_stat(case.lock, follow_symlinks=False)

        def changed_mode(value):
            return os.stat_result(
                (value.st_mode ^ 0o040, *value[1:]),
                {
                    name: getattr(value, name)
                    for name in ("st_atime_ns", "st_mtime_ns", "st_ctime_ns")
                },
            )

        def changed_stat(path, **kwargs):
            value = original_stat(path, **kwargs)
            return changed_mode(value) if Path(path) == case.lock else value

        def changed_fstat(fd):
            value = original_fstat(fd)
            return (
                changed_mode(value)
                if (value.st_dev, value.st_ino) == (info.st_dev, info.st_ino)
                else value
            )

        monkeypatch.setattr(case.facade, "stat", changed_stat)
        monkeypatch.setattr(case.facade, "fstat", changed_fstat)
    elif change == "mtime":
        os.utime(case.lock, ns=(1_234_000_000, 1_234_000_000))
    else:
        original_stat = case.facade.stat

        def changed_ancestor(path, **kwargs):
            value = original_stat(path, **kwargs)
            return (
                SimpleNamespace(st_dev=value.st_dev, st_ino=value.st_ino + 1)
                if Path(path) == case.lock.parent
                else value
            )

        monkeypatch.setattr(case.facade, "stat", changed_ancestor)
    if change == "mode":
        assert _fingerprint(_paths(plan), plan.target) != plan.target_fingerprint
    elif change == "directory_alias":
        with pytest.raises(ValueError, match="^destination_alias$"):
            _fingerprint(_paths(plan), plan.target)
    with pytest.raises(ValueError, match="^target_changed$"):
        recheck_targets(plan)
    if change == "directory_alias":
        assert saved.read_bytes() == original


@pytest.mark.parametrize("change", ("named-identity", "after-metadata"))
def test_windows_instance_lock_checks_pinned_before_named_and_after_state(
    monkeypatch, reviewed_instance_lock, change
):
    from tldw_chatbook.Backup_Recovery.restore_plan import _fingerprint

    case = reviewed_instance_lock
    fstat = case.facade.fstat
    calls = 0

    def changed_state(fd):
        nonlocal calls
        calls += 1
        if calls == 1 and change == "named-identity":
            case.lock.rename(case.lock.with_name("saved"))
            case.lock.write_bytes(b"test-only-exclusive-instance-body")
        elif calls == 2 and change == "after-metadata":
            os.utime(case.lock, ns=(1_234_000_000, 1_234_000_000))
        return fstat(fd)

    monkeypatch.setattr(case.facade, "fstat", changed_state)
    with pytest.raises(ValueError, match="^target_changed$"):
        _fingerprint((case.lock,), case.target)


def test_windows_preserved_lock_uses_reviewed_config_after_publication(
    reviewed_instance_lock,
):
    from tldw_chatbook.Backup_Recovery.preserved_groups import (
        preserved_settings_fingerprint,
    )
    from tldw_chatbook.Backup_Recovery.restore_plan import RestorePlan
    from tldw_chatbook.Backup_Recovery.storage_admission import _preview_reads

    case = reviewed_instance_lock
    plan = RestorePlan(
        "archive",
        "replace",
        (),
        (),
        ((case.target.items[1].logical_id, case.lock),),
        "reviewed",
        target=case.target,
    )
    with _preview_reads():
        before = preserved_settings_fingerprint(plan)
        case.selector.write_bytes(b"replaced-config-does-not-parse-as-TOML")
        assert preserved_settings_fingerprint(plan) == before
    assert case.lock.read_bytes() == b"test-only-exclusive-instance-body"


def test_windows_instance_observation_binds_mode_without_normalizing_it(
    reviewed_instance_lock,
):
    from tldw_chatbook.Backup_Recovery.restore_plan import _fingerprint

    case = reviewed_instance_lock
    case.lock.chmod(0o644)
    mode = case.facade.stat(case.lock, follow_symlinks=False).st_mode
    assert _fingerprint((case.lock,), case.target)
    assert case.facade.stat(case.lock, follow_symlinks=False).st_mode == mode


# Defined beside manifest() in the hypothesis-free test_archive_reader, so a
# child process that needs only this fixture (the UI lane installs no
# hypothesis) can import it; re-exported here for its many importers.
from Tests.Backup_Recovery.test_archive_reader import sealed


def test_isolated_maps_explicit_new_root_without_loading_current_config(
    tmp_path, monkeypatch
):
    from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore

    broken = tmp_path / "broken.toml"
    broken.write_text("not = [valid")
    monkeypatch.setenv("TLDW_CONFIG_PATH", str(broken))
    archive = sealed(tmp_path)
    destination = tmp_path / "new-profile"
    plan = plan_restore(
        archive, mode="isolated", destinations={"root": destination}, target=None
    )
    assert dict(plan.restore) == {"root": destination, "file": destination / "note.txt"}
    assert not destination.exists()
    assert broken.read_text() == "not = [valid"


@pytest.mark.parametrize("kind", ["relative", "existing", "directory_alias", "archive"])
def test_isolated_rejects_unsafe_destinations(tmp_path, kind):
    from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore

    archive = sealed(tmp_path)
    original = archive.path.read_bytes()
    destination = tmp_path / "new"
    if kind == "relative":
        destination = Path("relative")
    elif kind == "existing":
        destination.mkdir()
    elif kind == "directory_alias":
        create_directory_alias(destination, archive.path.parent)
    else:
        destination = archive.path.parent
    with pytest.raises(
        ValueError, match="^destination_alias$" if kind == "directory_alias" else None
    ):
        plan_restore(
            archive, mode="isolated", destinations={"root": destination}, target=None
        )
    assert archive.path.read_bytes() == original


def test_rejects_unknown_installed_owner(tmp_path):
    from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore

    archive = sealed(tmp_path, unknown=True)
    with pytest.raises(ValueError, match="unsupported_owner"):
        plan_restore(
            archive,
            mode="isolated",
            destinations={"root": tmp_path / "new"},
            target=None,
        )


def test_partial_archive_cannot_replace(tmp_path):
    from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore

    archive = sealed(tmp_path, partial=True)
    with pytest.raises(ValueError, match="partial_replacement"):
        plan_restore(
            archive,
            mode="replace",
            destinations={},
            target=Inventory((), True, "local", ()),
        )


def test_staging_rejects_changed_destination_and_preserves_live_bytes(tmp_path):
    from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore
    from tldw_chatbook.Backup_Recovery.staging import stage_restore

    archive = sealed(tmp_path)
    destination = tmp_path / "new"
    plan = plan_restore(
        archive, mode="isolated", destinations={"root": destination}, target=None
    )
    destination.mkdir()
    (destination / "arrived").write_text("new live work")
    with pytest.raises(ValueError, match="target_changed"):
        stage_restore(archive, plan, tmp_path / "work", Event())
    assert (destination / "arrived").read_text() == "new live work"


def test_stage_real_bytes_without_creating_destination(tmp_path):
    from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore
    from tldw_chatbook.Backup_Recovery.staging import stage_restore

    archive = sealed(tmp_path)
    destination = tmp_path / "new"
    plan = plan_restore(
        archive, mode="isolated", destinations={"root": destination}, target=None
    )
    candidate = stage_restore(archive, plan, tmp_path / "work", Event())
    descriptor = json.loads((candidate / "candidate.json").read_bytes())
    record = next(row for row in descriptor["artifacts"] if row["logical_id"] == "file")
    assert Path(record["candidate"]).read_bytes() == b"durable"
    assert record["sha256"] == hashlib.sha256(b"durable").hexdigest()
    assert not destination.exists()


def producer(doc):
    doc["producer_inventory"] = [
        {
            "logical_id": "root",
            "owner_id": "ui.state",
            "status": "included_directory",
            "dependencies": [],
            "shared_group": None,
        },
        {
            "logical_id": "file",
            "owner_id": "ui.state",
            "status": "included",
            "dependencies": ["root"],
            "shared_group": None,
        },
    ]


def test_replace_explicit_tree_retires_obsolete_and_preserves_outside(tmp_path):
    from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore

    archive = sealed(tmp_path, mutate=producer)
    destination = tmp_path / "live"
    destination.mkdir()
    old = destination / "obsolete"
    old.write_bytes(b"rollback needed")
    outside = tmp_path / "outside"
    outside.write_bytes(b"preserved")
    target = Inventory(
        (
            StorageItem("ui.state", "root", destination, "included_directory", ()),
            StorageItem("ui.state", "old", old, "included", ("root",)),
            StorageItem("ui.state", "outside", outside, "included", ()),
        ),
        True,
        "local",
        (),
    )
    plan = plan_restore(
        archive, mode="replace", destinations={"root": destination}, target=target
    )
    assert plan.retire == (("old", old),)
    assert plan.preserve == (("outside", outside),)
    assert old.read_bytes() == b"rollback needed"


def test_replace_unknown_current_child_is_not_retired(tmp_path):
    from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore

    archive = sealed(tmp_path, mutate=producer)
    destination = tmp_path / "live"
    destination.mkdir()
    unknown = destination / "unknown"
    unknown.write_text("do not delete")
    target = Inventory(
        (StorageItem("ui.state", "root", destination, "included_directory", ()),),
        True,
        "local",
        (),
    )
    with pytest.raises(ValueError, match="target_owner_unclassified"):
        plan_restore(
            archive, mode="replace", destinations={"root": destination}, target=target
        )
    assert unknown.read_text() == "do not delete"


def test_partial_complete_group_can_stage_and_incomplete_group_refuses(tmp_path):
    from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore

    archive = sealed(tmp_path, partial=True)
    assert (
        plan_restore(
            archive,
            mode="isolated",
            destinations={"root": tmp_path / "new"},
            target=None,
        ).mode
        == "isolated"
    )
    bad = tmp_path / "bad"
    bad.mkdir()
    archive = sealed(
        bad,
        partial=True,
        mutate=lambda doc: doc["dependency_groups"][0].update(complete=False),
    )
    with pytest.raises(ValueError, match="dependency_group_incomplete"):
        plan_restore(
            archive, mode="isolated", destinations={"root": bad / "new"}, target=None
        )


def test_cancelled_staging_never_creates_live_target(tmp_path):
    from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore
    from tldw_chatbook.Backup_Recovery.staging import stage_restore

    archive = sealed(tmp_path)
    destination = tmp_path / "new"
    plan = plan_restore(
        archive, mode="isolated", destinations={"root": destination}, target=None
    )
    cancel = Event()
    cancel.set()
    with pytest.raises(InterruptedError):
        stage_restore(archive, plan, tmp_path / "work", cancel)
    assert not destination.exists()
    assert not list(tmp_path.glob(".chatbook-restore-*"))


def test_transitive_producer_dependency_cannot_be_omitted(tmp_path):
    from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore

    def missing(doc):
        producer(doc)
        doc["producer_inventory"][1]["dependencies"].append("missing")
        doc["producer_inventory"].append(
            {
                "logical_id": "missing",
                "owner_id": "ui.state",
                "status": "unsupported",
                "dependencies": [],
                "shared_group": None,
            }
        )
        doc["exclusions"].append({"logical_id": "missing", "reason": "unsupported"})

    archive = sealed(tmp_path, partial=True, mutate=missing)
    with pytest.raises(ValueError, match="dependency_group_incomplete"):
        plan_restore(
            archive,
            mode="isolated",
            destinations={"root": tmp_path / "new"},
            target=None,
        )


def test_config_remaps_explicit_local_selector_and_freezes_fresh_profile(tmp_path):
    import tomllib

    from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore
    from tldw_chatbook.Backup_Recovery.staging import stage_restore

    def config(doc):
        doc["owners"][0]["owner_id"] = "config"
        doc["files"][0].update(owner_id="config", logical_id="profile:profile:config")
        doc["dependency_groups"][0]["members"] = ["profile:profile:config"]

    archive = sealed(
        tmp_path,
        mutate=config,
        data=b'[general]\nusers_name="original"\n[paths]\ndata_dir="/never/use/original"\n',
    )
    destination = tmp_path / "config-root"
    plan = plan_restore(
        archive,
        mode="isolated",
        destinations={
            "root": destination,
            "profile:profile:paths.data_dir": tmp_path / "new-data",
        },
        target=None,
        profile_names={"profile": "chosen_recovered_name"},
    )
    candidate = stage_restore(archive, plan, tmp_path / "work", Event())
    descriptor = json.loads((candidate / "candidate.json").read_bytes())
    artifact = next(row for row in descriptor["artifacts"] if row["kind"] == "file")
    config_data = tomllib.loads(Path(artifact["candidate"]).read_text())
    assert config_data["paths"]["data_dir"] == str(tmp_path / "new-data")
    assert config_data["general"]["users_name"] == dict(plan.profile_names)["profile"]
    assert config_data["general"]["users_name"] != "original"


def _alias_archive(tmp_path, owner, *, synthetic=False):
    """One file captured for two profiles: alias rows sharing one group.

    ``synthetic`` gives each alias its own synthetic root, as capture writes a
    single file's root.
    """

    def aliases(doc):
        producer(doc)
        for row in (*doc["producer_inventory"], *doc["owners"], *doc["files"]):
            row["owner_id"] = owner
        doc["directories"][0]["synthetic"] = synthetic
        doc["directories"].append(
            {
                **doc["directories"][0],
                "logical_id": "other-root",
                "root_id": "other-root",
            }
        )
        doc["files"].append(
            {
                **doc["files"][0],
                "logical_id": "alias",
                "root_id": "other-root",
                "parent_id": "other-root",
                "payload": "payload/2",
            }
        )
        doc["producer_inventory"][1]["shared_group"] = "shared"
        doc["producer_inventory"].extend(
            [
                {
                    "logical_id": "other-root",
                    "owner_id": owner,
                    "status": "included_directory",
                    "dependencies": [],
                    "shared_group": None,
                },
                {
                    "logical_id": "alias",
                    "owner_id": owner,
                    "status": "included",
                    "dependencies": ["other-root"],
                    "shared_group": "shared",
                },
            ]
        )
        doc["dependency_groups"].append(
            {"group_id": "alias-group", "members": ["alias"], "complete": True}
        )

    return sealed(tmp_path, mutate=aliases)


def _refusal(call):
    try:
        call()
    except ValueError as error:
        return str(error)
    return None


def test_shared_alias_cannot_be_split_by_forged_independent_groups(tmp_path):
    from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore

    archive = _alias_archive(tmp_path, "ui.state")
    with pytest.raises(ValueError, match="shared_scope_expansion_required"):
        plan_restore(
            archive,
            mode="isolated",
            destinations={"root": tmp_path / "new"},
            target=None,
        )


@pytest.mark.parametrize("owner", ["tamagotchi.config", "ui.state"])
@pytest.mark.parametrize("folders", ["differ", "shared", "one-selected"])
def test_only_pet_aliases_restore_into_each_profiles_own_folder(
    tmp_path, owner, folders
):
    """TASK-42000: a backup of several profiles holds their once-shared pet
    files as aliases, each in its own synthetic root as capture writes them.
    With every alias selected, each restores into its own profile's folder;
    sent into one shared folder, they are accepted as one deduplicated file,
    as any owner's aliases are (every co-foldered profile is selected and the
    bytes are identical). Selecting only some of them still refuses, so a
    restore never overwrites a pet file another profile in that folder reads."""
    from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore

    archive = _alias_archive(tmp_path, owner, synthetic=True)
    destinations = {"root": tmp_path / "alpha"}
    if folders != "one-selected":
        destinations["other-root"] = tmp_path / (
            "beta" if folders == "differ" else "alpha"
        )
    plans = []
    refusal = _refusal(
        lambda: plans.append(
            plan_restore(
                archive, mode="isolated", destinations=destinations, target=None
            )
        )
    )
    if folders == "one-selected":
        assert refusal == "shared_scope_expansion_required"
        return
    if owner == "ui.state" and folders == "differ":
        assert refusal == "shared_target_split"
        return
    assert refusal is None
    restore = dict(plans[0].restore)
    assert restore["file"] == tmp_path / "alpha" / "note.txt"
    assert restore["alias"] == destinations["other-root"] / "note.txt"
    if folders == "shared":
        # Both aliases share the one deduplicated destination.
        assert restore["alias"] == restore["file"]


def test_empty_root_stages_supported_directory_metadata(tmp_path):
    from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore
    from tldw_chatbook.Backup_Recovery.staging import stage_restore

    def empty(doc):
        doc["files"] = []
        doc["dependency_groups"] = []
        doc["directories"][0]["metadata"].update(mtime_ns=1_234_000_000, mode=448)
        producer(doc)
        doc["producer_inventory"] = doc["producer_inventory"][:1]

    archive = sealed(tmp_path, mutate=empty)
    plan = plan_restore(
        archive, mode="isolated", destinations={"root": tmp_path / "new"}, target=None
    )
    stage = stage_restore(archive, plan, tmp_path / "work", Event())
    row = json.loads((stage / "candidate.json").read_bytes())["artifacts"][0]
    assert Path(row["candidate"]).stat().st_mtime_ns == 1_234_000_000


def test_newer_schema_refuses_before_destination_creation(tmp_path):
    from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore

    archive = sealed(
        tmp_path, mutate=lambda doc: doc["owners"][0].update(schema_version=999)
    )
    with pytest.raises(ValueError, match="unsupported_schema_version"):
        plan_restore(
            archive,
            mode="isolated",
            destinations={"root": tmp_path / "new"},
            target=None,
        )
    assert not (tmp_path / "new").exists()


def test_real_older_sqlite_migrates_only_private_candidate(tmp_path):
    import sqlite3
    from contextlib import closing

    from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore
    from tldw_chatbook.Backup_Recovery.staging import stage_restore
    from tldw_chatbook.Research_Interop.recovery import recovery_adapters

    owner = recovery_adapters()[0]
    source = tmp_path / "older.db"
    with closing(sqlite3.connect(source)) as db:
        for sql in owner.schema_policy().schema_sql[0][1]:
            if not sql.startswith("CREATE TABLE sqlite_sequence"):
                db.execute(sql)
        db.execute(
            "INSERT INTO research_runs(id,query,created_at,updated_at) VALUES ('kept','nebula','now','now')"
        )
        db.commit()
    original = source.read_bytes()

    def research(doc):
        doc["owners"][0].update(owner_id=owner.owner_id, schema_version=0)
        doc["files"][0]["owner_id"] = owner.owner_id

    archive = sealed(tmp_path, mutate=research, data=original)
    plan = plan_restore(
        archive, mode="isolated", destinations={"root": tmp_path / "new"}, target=None
    )
    candidate = stage_restore(archive, plan, tmp_path / "work", Event())
    rows = json.loads((candidate / "candidate.json").read_bytes())["artifacts"]
    path = Path(next(row for row in rows if row["kind"] == "file")["candidate"])
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (1,)
        assert db.execute(
            "SELECT query,lease_attempts FROM research_runs"
        ).fetchall() == [("nebula", 0)]
    assert source.read_bytes() == original


@pytest.mark.parametrize("dictionary", [False, True])
def test_shipped76_archive_stages_installed_schema_without_changing_source(
    tmp_path, dictionary
):
    import sqlite3
    from contextlib import closing

    from Tests.Backup_Recovery.test_chachanotes_native76_compatibility import (
        _checkpoint_state,
        _owner,
        _shipped76,
    )
    from Tests.DB.test_chachanotes_v77_agent_chat_starts_migration import (
        _assert_legacy_queue_quarantine,
    )
    from tldw_chatbook.Backup_Recovery import sqlite_validation as validation
    from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore
    from tldw_chatbook.Backup_Recovery.staging import stage_restore

    source = tmp_path / "shipped.sqlite"
    before, messages, indexes = _shipped76(source, dictionary=dictionary)
    original = source.read_bytes()
    owner = _owner()
    assert validation.validate_candidate(owner, source, Event(), migrate=False) == ()

    def primary(doc):
        producer(doc)
        doc["directories"][0]["synthetic"] = True
        doc["owners"][0].update(owner_id=owner.owner_id, schema_version=76)
        doc["files"][0]["owner_id"] = owner.owner_id
        logical_id = "profile:profile:" + owner.owner_id
        doc["files"][0]["logical_id"] = logical_id
        doc["dependency_groups"][0]["members"] = [logical_id]
        for row in doc["producer_inventory"]:
            row["owner_id"] = owner.owner_id
            if row["logical_id"] == "file":
                row["logical_id"] = logical_id

    archive = sealed(tmp_path, mutate=primary, data=original)
    archive_paths = (tmp_path / "fixture.zip", archive.path)
    archive_bytes = tuple(path.read_bytes() for path in archive_paths)
    destination = tmp_path / "new"
    plan = plan_restore(
        archive, mode="isolated", destinations={"root": destination}, target=None
    )
    assert plan.local_snapshot is None
    candidate = stage_restore(archive, plan, tmp_path / "work", Event())
    rows = json.loads((candidate / "candidate.json").read_bytes())["artifacts"]
    path = Path(next(row for row in rows if row["kind"] == "file")["candidate"])
    assert validation.validated_schema_version(owner, path, Event()) == max(
        owner.schema_policy().versions
    )
    after, restored_messages, restored_indexes = _checkpoint_state(path)
    # Columns later migrations add (agent_chat_start_attempt_id, then
    # mixin_snapshot_schema_version in 7970fbcada) are NULL on old receipts.
    added = set(after[0]) - set(before[0])
    assert "agent_chat_start_attempt_id" in added
    for row in after:
        assert {row.pop(column) for column in added} == {None}, added
    assert after == before
    # Likewise messages (attachment_display_name in 15616628ee).
    added = set(restored_messages[0]) - set(messages[0])
    for row in restored_messages:
        assert {row.pop(column) for column in added} <= {None}, added
    assert restored_messages == messages
    assert all(index in restored_indexes for index in indexes)
    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

    db = CharactersRAGDB(path, client_id="restored-read")
    try:
        assert tuple(db.get_connection().execute("PRAGMA quick_check").fetchone()) == (
            "ok",
        )
        _assert_legacy_queue_quarantine(db)
    finally:
        db.close_connection()
    assert source.read_bytes() == original
    assert tuple(path.read_bytes() for path in archive_paths) == archive_bytes
    assert not destination.exists()


def test_synthetic_container_does_not_authorize_sibling_retirement(tmp_path):
    from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore

    def synthetic(doc):
        producer(doc)
        doc["directories"][0]["synthetic"] = True

    archive = sealed(tmp_path, mutate=synthetic)
    destination = tmp_path / "live"
    destination.mkdir()
    sibling = destination / "unrelated"
    sibling.write_text("preserved")
    target = Inventory(
        (
            StorageItem("ui.state", "root", destination, "included_directory", ()),
            StorageItem("ui.state", "sibling", sibling, "included", ()),
        ),
        True,
        "local",
        (),
    )
    plan = plan_restore(
        archive, mode="replace", destinations={"root": destination}, target=target
    )
    assert plan.retire == ()
    assert ("sibling", sibling) in plan.preserve
    assert "root" not in dict(plan.restore)


def test_multiple_synthetic_roots_share_new_local_parent_without_file_collision(
    tmp_path,
):
    from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore
    from tldw_chatbook.Backup_Recovery.staging import stage_restore

    def synthetic(doc):
        doc["directories"][0]["synthetic"] = True
        doc["directories"].append(
            {
                **doc["directories"][0],
                "logical_id": "other-root",
                "root_id": "other-root",
            }
        )
        doc["files"].append(
            {
                **doc["files"][0],
                "logical_id": "other-file",
                "root_id": "other-root",
                "parent_id": "other-root",
                "relative_path": "other.txt",
                "payload": "payload/2",
            }
        )
        doc["dependency_groups"][0]["members"].append("other-file")

    archive = sealed(tmp_path, mutate=synthetic)
    destination = tmp_path / "new"
    plan = plan_restore(
        archive,
        mode="isolated",
        destinations={"root": destination, "other-root": destination},
        target=None,
    )
    stage = stage_restore(archive, plan, tmp_path / "work", Event())
    rows = json.loads((stage / "candidate.json").read_bytes())["artifacts"]
    assert sum(row["publication_unit"] for row in rows) == 1
    assert {Path(row["candidate"]).name for row in rows if row["kind"] == "file"} == {
        "note.txt",
        "other.txt",
    }
    assert not destination.exists()


def test_replace_includes_exact_sqlite_sidecars_in_rollback_scope(tmp_path):
    from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore

    def database(doc):
        producer(doc)
        doc["directories"][0]["synthetic"] = True
        doc["owners"][0].update(owner_id="research.local", schema_version=1)
        doc["files"][0]["owner_id"] = "research.local"
        for row in doc["producer_inventory"]:
            row["owner_id"] = "research.local"

    archive = sealed(tmp_path, mutate=database)
    destination = tmp_path / "live"
    destination.mkdir()
    database_path = destination / "note.txt"
    database_path.write_bytes(b"original data")
    wal = destination / "note.txt-wal"
    wal.write_bytes(b"committed WAL must reach safety copy")
    target = Inventory(
        (
            StorageItem("research.local", "file", database_path, "included", ()),
            StorageItem(
                "sqlite.transient", "wal", wal, "intentionally_excluded", ("file",)
            ),
        ),
        True,
        "local",
        (),
    )
    plan = plan_restore(
        archive, mode="replace", destinations={"root": destination}, target=target
    )
    assert plan.retire == (("wal", wal),)
    assert wal.read_bytes() == b"committed WAL must reach safety copy"


def test_unqualified_target_volume_creates_no_candidates(tmp_path, monkeypatch):
    from tldw_chatbook.Backup_Recovery import qualification
    from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore
    from tldw_chatbook.Backup_Recovery.staging import stage_restore

    archive = sealed(tmp_path)
    plan = plan_restore(
        archive, mode="isolated", destinations={"root": tmp_path / "new"}, target=None
    )
    monkeypatch.setattr(
        qualification,
        "qualified_for",
        lambda *args: (False, "native_platform_unqualified"),
    )
    with pytest.raises(ValueError, match="native_platform_unqualified"):
        stage_restore(archive, plan, tmp_path / "work", Event())
    assert not list(tmp_path.glob(".chatbook-restore-*"))


def test_metadata_normalization_and_legacy_omission_are_explicit(tmp_path):
    from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore
    from tldw_chatbook.Backup_Recovery.staging import stage_restore

    archive = sealed(tmp_path)
    plan = plan_restore(
        archive, mode="isolated", destinations={"root": tmp_path / "new"}, target=None
    )
    assert "metadata_unavailable:file" in plan.issues
    second = tmp_path / "second"
    second.mkdir()
    archive = sealed(
        second,
        mutate=lambda doc: doc["files"][0].update(
            metadata={"version": 1, "mode": 420, "mtime_ns": 1234000000}
        ),
    )
    plan = plan_restore(
        archive, mode="isolated", destinations={"root": second / "new"}, target=None
    )
    assert "metadata_normalized:file" in plan.issues
    candidate = stage_restore(archive, plan, second / "work", Event())
    row = next(
        row
        for row in json.loads((candidate / "candidate.json").read_bytes())["artifacts"]
        if row["logical_id"] == "file"
    )
    assert row["desired_metadata"]["mode"] == 0o644
    assert row["applied_metadata"]["mode"] == 0o600
    assert Path(row["candidate"]).stat().st_mtime_ns == 1234000000


@pytest.mark.parametrize("platform_name", ["nt", "posix"])
@pytest.mark.parametrize(
    "kind,mtime_ns",
    [
        ("file", 1_234_000_099),
        ("directory", 1_234_000_099),
        ("file", 1_234_000_000),
        ("directory", 1_234_000_000),
        ("file", None),
    ],
)
def test_applied_metadata_matches_target_platform_without_changing_desired(
    tmp_path, monkeypatch, platform_name, kind, mtime_ns
):
    from tldw_chatbook.Backup_Recovery import restore_plan

    desired = {"version": 1, "mode": 0o700, "mtime_ns": mtime_ns}

    def metadata(doc):
        row = doc["files" if kind == "file" else "directories"][0]
        row["metadata"] = None if mtime_ns is None else desired

    archive = sealed(tmp_path, mutate=metadata)
    manifest_bytes = archive.manifest_bytes
    monkeypatch.setattr(
        restore_plan,
        "os",
        SimpleNamespace(
            name=platform_name,
            stat=restore_plan.os.stat,
            listdir=restore_plan.os.listdir,
        ),
    )
    plan = restore_plan.plan_restore(
        archive, mode="isolated", destinations={"root": tmp_path / "new"}, target=None
    )
    key = "file" if kind == "file" else "root"
    original, applied = next(
        (old, new) for item, old, new in plan.metadata if item == key
    )
    private_mode = 0o600 if kind == "file" else 0o700
    if mtime_ns is None:
        assert original is None
        assert applied.model_dump() == {
            "version": 1,
            "mode": private_mode,
            "mtime_ns": 0,
        }
        assert "metadata_unavailable:" + key in plan.issues
    else:
        assert original.model_dump() == desired
        assert applied.mode == (private_mode if platform_name == "nt" else 0o700)
        assert applied.mtime_ns == (
            mtime_ns // 100 * 100 if platform_name == "nt" else mtime_ns
        )
        assert ("metadata_normalized:" + key in plan.issues) == (applied != original)
    assert archive.manifest_bytes == manifest_bytes


@settings(max_examples=20, deadline=None)
@given(
    mtime_ns=st.integers(min_value=0, max_value=2**63 - 1),
    mode=st.integers(min_value=0, max_value=0o777),
)
def test_windows_applied_metadata_is_private_and_representable(
    tmp_path_factory, mtime_ns, mode
):
    from tldw_chatbook.Backup_Recovery import restore_plan

    root = tmp_path_factory.mktemp("windows-metadata")
    desired = {"version": 1, "mode": mode, "mtime_ns": mtime_ns}

    def metadata(doc):
        for row in (*doc["directories"], *doc["files"]):
            row["metadata"] = desired

    archive = sealed(root, mutate=metadata)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            restore_plan,
            "os",
            SimpleNamespace(
                name="nt", stat=restore_plan.os.stat, listdir=restore_plan.os.listdir
            ),
        )
        plan = restore_plan.plan_restore(
            archive, mode="isolated", destinations={"root": root / "new"}, target=None
        )
    for key, original, applied in plan.metadata:
        assert original.model_dump() == desired
        assert applied.mode == (0o700 if key == "root" else 0o600)
        assert applied.mtime_ns % 100 == 0
        assert 0 <= original.mtime_ns - applied.mtime_ns < 100


def test_credential_material_is_validated_privately_without_profile_destination(
    tmp_path, monkeypatch
):
    from Tests.Backup_Recovery.test_archive_reader import manifest
    from tldw_chatbook.Backup_Recovery import archive_reader, credentials
    from tldw_chatbook.Backup_Recovery.archive_models import SealedArchive
    from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore
    from tldw_chatbook.Backup_Recovery.staging import stage_restore

    doc = manifest(b"durable")
    doc["owners"] = [
        {"owner_id": "ui.state", "schema_version": 1, "capabilities": []},
        {"owner_id": "recovery.credentials", "schema_version": 1, "capabilities": []},
    ]
    doc["files"][0]["owner_id"] = "ui.state"
    material = json.dumps({"version": 1, "mode": "include", "records": []}).encode()
    doc["credential_policy"] = "include"
    doc["directories"].append(
        {
            **doc["directories"][0],
            "logical_id": "credential-root",
            "root_id": "credential-root",
            "synthetic": True,
        }
    )
    doc["files"].append(
        {
            **doc["files"][0],
            "logical_id": "credentials",
            "root_id": "credential-root",
            "parent_id": "credential-root",
            "relative_path": "credential-recovery.json",
            "owner_id": "recovery.credentials",
            "payload": "payload/credential-recovery.json",
            "size": len(material),
            "sha256": hashlib.sha256(material).hexdigest(),
        }
    )
    doc["dependency_groups"].append(
        {"group_id": "credentials", "members": ["credentials"], "complete": True}
    )
    private = tmp_path / "sealed"
    private.mkdir(mode=0o700)
    source = private / "decrypted.zip"
    with zipfile.ZipFile(source, "w") as container:
        container.writestr("manifest.json", json.dumps(doc))
        container.writestr("payload/1", b"durable")
        container.writestr("payload/credential-recovery.json", material)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    canonical = archive_reader._inspect(source, ArchiveLimits(), True, Event(), digest)
    archive = SealedArchive(source, digest, canonical)
    monkeypatch.setattr(
        credentials,
        "_credential_store",
        lambda: pytest.fail("no keyring needed for empty material"),
    )
    plan = plan_restore(
        archive, mode="isolated", destinations={"root": tmp_path / "new"}, target=None
    )
    candidate = stage_restore(archive, plan, tmp_path / "work", Event())
    descriptor = json.loads((candidate / "candidate.json").read_bytes())
    assert descriptor["credential_scopes"] == {}
    assert "credentials" not in {row["logical_id"] for row in descriptor["artifacts"]}
    assert (candidate / "credential-recovery.json").read_bytes() == material


def test_producer_optional_exclusion_is_preserved_inside_existing_tree(tmp_path):
    from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore
    from tldw_chatbook.Backup_Recovery.staging import stage_restore

    def excluded(doc):
        producer(doc)
        doc["producer_inventory"].append(
            {
                "logical_id": "optional",
                "owner_id": "ui.state",
                "status": "intentionally_excluded",
                "dependencies": [],
                "shared_group": None,
            }
        )
        doc["exclusions"].append(
            {"logical_id": "optional", "reason": "intentionally_excluded"}
        )

    archive = sealed(tmp_path, mutate=excluded)
    destination = tmp_path / "live"
    destination.mkdir()
    optional = destination / "optional"
    optional.write_bytes(b"keep outside replacement")
    target = Inventory(
        (
            StorageItem("ui.state", "root", destination, "included_directory", ()),
            StorageItem("ui.state", "optional", optional, "included", ()),
        ),
        True,
        "local",
        (),
    )
    plan = plan_restore(
        archive, mode="replace", destinations={"root": destination}, target=target
    )
    assert plan.retire == ()
    assert plan.preserve == (("optional", optional),)
    stage = stage_restore(archive, plan, tmp_path / "work", Event())
    rows = json.loads((stage / "candidate.json").read_bytes())["artifacts"]
    assert not next(row for row in rows if row["logical_id"] == "root")[
        "publication_unit"
    ]
    assert optional.read_bytes() == b"keep outside replacement"


def test_cancel_after_private_copy_cleans_candidates_without_touching_live_data(
    tmp_path, monkeypatch
):
    from tldw_chatbook.Backup_Recovery import staging
    from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore

    archive = sealed(tmp_path)
    destination = tmp_path / "new"
    plan = plan_restore(
        archive, mode="isolated", destinations={"root": destination}, target=None
    )
    cancel = Event()
    original = staging._copy

    def copied(*args):
        result = original(*args)
        cancel.set()
        return result

    monkeypatch.setattr(staging, "_copy", copied)
    with pytest.raises(InterruptedError):
        staging.stage_restore(archive, plan, tmp_path / "work", cancel)
    assert not destination.exists()
    assert not list(tmp_path.glob(".chatbook-restore-*"))
    assert not list((tmp_path / "work").iterdir())


def test_insufficient_space_refuses_before_candidate_writes(tmp_path, monkeypatch):
    from collections import namedtuple

    from tldw_chatbook.Backup_Recovery import staging
    from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore

    archive = sealed(tmp_path)
    plan = plan_restore(
        archive, mode="isolated", destinations={"root": tmp_path / "new"}, target=None
    )
    usage = namedtuple("Usage", "total used free")
    monkeypatch.setattr(staging.shutil, "disk_usage", lambda path: usage(100, 100, 0))
    with pytest.raises(ValueError, match="insufficient_space"):
        staging.stage_restore(archive, plan, tmp_path / "work", Event())
    assert not (tmp_path / "work").exists()


def test_config_identity_is_explicit_and_mapped_raw_store_is_reachable(tmp_path):
    import tomllib

    from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore
    from tldw_chatbook.Backup_Recovery.staging import stage_restore

    def config_with_state(doc):
        doc["owners"][0]["owner_id"] = "config"
        doc["owners"].append(
            {"owner_id": "ui.state", "schema_version": 1, "capabilities": []}
        )
        doc["files"][0].update(
            owner_id="config",
            logical_id="profile:profile:config",
            relative_path="config.toml",
        )
        doc["files"].append(
            {
                **doc["files"][0],
                "owner_id": "ui.state",
                "logical_id": "profile:profile:ui.state",
                "relative_path": "ui_state.toml",
                "payload": "payload/2",
            }
        )
        doc["dependency_groups"][0]["members"] = [
            "profile:profile:config",
            "profile:profile:ui.state",
        ]

    archive = sealed(
        tmp_path, mutate=config_with_state, data=b'[general]\nusers_name="original"\n'
    )
    destination = tmp_path / "config-root"
    plan = plan_restore(
        archive,
        mode="isolated",
        destinations={
            "root": destination,
            "profile:profile:paths.data_dir": tmp_path / "data",
        },
        target=None,
        profile_names={"profile": "chosen_local_name"},
    )
    candidate = stage_restore(archive, plan, tmp_path / "work", Event())
    rows = json.loads((candidate / "candidate.json").read_bytes())["artifacts"]
    actual = tomllib.loads(
        Path(
            next(row for row in rows if row["logical_id"] == "profile:profile:config")[
                "candidate"
            ]
        ).read_text()
    )
    assert actual["general"]["users_name"] == "chosen_local_name"
    assert (
        dict(plan.restore)["profile:profile:ui.state"] == destination / "ui_state.toml"
    )


def test_selected_shared_files_remain_one_physical_candidate(tmp_path):
    from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore
    from tldw_chatbook.Backup_Recovery.staging import stage_restore

    def aliases(doc):
        producer(doc)
        doc["directories"][0]["synthetic"] = True
        doc["directories"].append(
            {
                **doc["directories"][0],
                "logical_id": "alias-root",
                "root_id": "alias-root",
            }
        )
        doc["files"].append(
            {
                **doc["files"][0],
                "logical_id": "alias",
                "root_id": "alias-root",
                "parent_id": "alias-root",
                "payload": "payload/2",
            }
        )
        doc["producer_inventory"][1]["shared_group"] = "shared"
        doc["producer_inventory"].extend(
            [
                {
                    "logical_id": "alias-root",
                    "owner_id": "ui.state",
                    "status": "included_directory",
                    "dependencies": [],
                    "shared_group": None,
                },
                {
                    "logical_id": "alias",
                    "owner_id": "ui.state",
                    "status": "included",
                    "dependencies": ["alias-root"],
                    "shared_group": "shared",
                },
            ]
        )
        doc["dependency_groups"][0]["members"].append("alias")

    archive = sealed(tmp_path, mutate=aliases)
    destination = tmp_path / "new"
    plan = plan_restore(
        archive,
        mode="isolated",
        destinations={"root": destination, "alias-root": destination},
        target=None,
    )
    candidate = stage_restore(archive, plan, tmp_path / "work", Event())
    rows = json.loads((candidate / "candidate.json").read_bytes())["artifacts"]
    files = [Path(row["candidate"]) for row in rows if row["kind"] == "file"]
    assert len(files) == 2
    assert files[0] == files[1]
    assert files[0].read_bytes() == b"durable"


from Tests.Backup_Recovery.test_file_inventory import (
    installed_model as installed_model,  # noqa: PLC0414
)


def archive_entries(tmp_path, config, entries, *, include_config=True, mutate=None):
    """Use the current producer serializer with real installed-owner payloads."""
    import shutil

    import toml

    from tldw_chatbook.Backup_Recovery.capture import _manifest_for
    from tldw_chatbook.Backup_Recovery.config_adapter import config_adapter
    from tldw_chatbook.Backup_Recovery.models import DISCOVERY_CONTEXT_KEY
    from tldw_chatbook.Backup_Recovery.owner_registry import install_adapters

    install_adapters()
    selector = config[DISCOVERY_CONTEXT_KEY].config_path
    selector.write_text(
        toml.dumps({k: v for k, v in config.items() if k != DISCOVERY_CONTEXT_KEY})
    )
    entries = tuple(
        item for item in entries if not item.logical_id.endswith(":participant_pending")
    )
    if include_config:
        entries = (*config_adapter().discover(config), *entries)
    inventory = Inventory(tuple(entries), True, "scope", ())
    stage = tmp_path / "serialized"
    (stage / "payload").mkdir(parents=True)
    staged = []
    for index, item in enumerate(entries):
        if item.status == "included":
            path = stage / "payload" / str(index)
            shutil.copyfile(item.path, path)
            staged.append((item, path))
    manifest = _manifest_for(
        inventory,
        staged,
        {},
        {
            "root": stage,
            "versions": {},
            "cancel": Event(),
            "mode": "exclude",
            "encrypted": False,
            "limits": ArchiveLimits(),
        },
        (),
    )
    doc = json.loads(manifest)
    if mutate is not None:
        mutate(doc)
        manifest = json.dumps(doc).encode()
    archive_path = tmp_path / "actual.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("manifest.json", manifest)
        for _, path in staged:
            archive.write(path, path.relative_to(stage))
    return acquire(
        archive_path, tmp_path / "sealed", ArchiveLimits(), None, Event()
    ), doc


@pytest.mark.parametrize("mode", ["isolated", "replace"])
def test_real_model_bundle_config_uses_only_selected_static_paths(
    installed_model, tmp_path, mode
):
    from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore
    from tldw_chatbook.Backup_Recovery.staging import stage_restore

    _store, _desc, config, adapter = installed_model
    config["database"] = {"media_db_path": "/old-machine/unselected.db"}
    archive, doc = archive_entries(tmp_path, config, adapter.discover(config))
    new_data = tmp_path / "new-data"
    destinations = {
        row["logical_id"]: (
            tmp_path / "new-config"
            if row.get("synthetic")
            else new_data / "Local" / "models"
        )
        for row in doc["directories"]
        if row["parent_id"] is None
    }
    destinations["profile:p:paths.data_dir"] = new_data
    plan = plan_restore(
        archive,
        mode=mode,
        destinations=destinations,
        target=None if mode == "isolated" else Inventory((), True, "target", ()),
        profile_names={"p": "Local"},
    )
    result = stage_restore(archive, plan, tmp_path / "work", Event())
    records = json.loads((result / "candidate.json").read_bytes())["artifacts"]
    assert any(
        Path(row["candidate"]).read_bytes() == b"actual model payload"
        for row in records
        if row["kind"] == "file"
    )
    assert not new_data.exists()


def test_missing_local_parents_are_explicit_private_container_candidates(tmp_path):
    from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore
    from tldw_chatbook.Backup_Recovery.staging import stage_restore

    archive = sealed(tmp_path)
    destination = tmp_path / "missing" / "user" / "root"
    plan = plan_restore(
        archive, mode="isolated", destinations={"root": destination}, target=None
    )
    result = stage_restore(archive, plan, tmp_path / "work", Event())
    descriptor = json.loads((result / "candidate.json").read_bytes())
    assert [Path(row["destination"]) for row in descriptor["containers"]] == [
        tmp_path / "missing",
        tmp_path / "missing" / "user",
    ]
    assert all(
        not list(Path(row["candidate"]).iterdir()) for row in descriptor["containers"]
    )
    assert not (tmp_path / "missing").exists()


def test_unreadable_metadata_is_disclosed_and_private_candidates_remain_usable(
    tmp_path,
):
    from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore
    from tldw_chatbook.Backup_Recovery.staging import stage_restore

    def no_access(doc):
        doc["directories"][0]["metadata"]["mode"] = 0
        doc["files"][0]["metadata"] = {"version": 1, "mode": 0, "mtime_ns": 0}

    archive = sealed(tmp_path, mutate=no_access)
    plan = plan_restore(
        archive, mode="isolated", destinations={"root": tmp_path / "new"}, target=None
    )
    result = stage_restore(archive, plan, tmp_path / "work", Event())
    rows = json.loads((result / "candidate.json").read_bytes())["artifacts"]
    assert all(
        row["applied_metadata"]["mode"]
        & (0o700 if row["kind"] == "directory" else 0o600)
        == (0o700 if row["kind"] == "directory" else 0o600)
        for row in rows
    )
    assert "metadata_normalized:file" in plan.issues


@pytest.mark.parametrize("empty", [False, True])
def test_coherent_external_owner_still_requires_new_destination(tmp_path, empty):
    from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore

    def external(doc):
        doc["owners"][0]["owner_id"] = "external.files"
        doc["files"][0]["owner_id"] = "external.files"
        producer(doc)
        for item in doc["producer_inventory"]:
            item["owner_id"] = "external.files"
        if empty:
            doc["files"] = []
            doc["producer_inventory"] = doc["producer_inventory"][:1]
            doc["dependency_groups"] = []

    archive = sealed(tmp_path, mutate=external)
    destination = tmp_path / "existing"
    destination.mkdir()
    target = Inventory(
        (StorageItem("external.files", "root", destination, "included_directory", ()),),
        True,
        "target",
        (),
    )
    with pytest.raises(ValueError, match="external_destination_exists"):
        plan_restore(
            archive, mode="replace", destinations={"root": destination}, target=target
        )


def test_work_directory_cannot_be_a_preserved_live_target(tmp_path):
    from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore
    from tldw_chatbook.Backup_Recovery.staging import stage_restore

    archive = sealed(tmp_path)
    preserved = tmp_path / "preserved"
    preserved.mkdir(mode=0o700)
    target = Inventory(
        (StorageItem("ui.state", "preserved", preserved, "included_directory", ()),),
        True,
        "target",
        (),
    )
    plan = plan_restore(
        archive, mode="isolated", destinations={"root": tmp_path / "new"}, target=target
    )
    before = preserved.stat()
    with pytest.raises(ValueError, match="staging_target_alias"):
        stage_restore(archive, plan, preserved, Event())
    assert preserved.stat().st_mtime_ns == before.st_mtime_ns


@pytest.mark.parametrize("mode", ["isolated", "replace"])
@pytest.mark.parametrize("forged_synthetic", [None, False, True])
def test_real_persona_core_bundle_never_discovers_unpublished_target(
    tmp_path, mode, monkeypatch, forged_synthetic
):
    from Tests.Backup_Recovery.test_created_persona_subtree_rollback import (
        _seed_persona,
    )
    from tldw_chatbook.Backup_Recovery.models import (
        DISCOVERY_CONTEXT_KEY,
        DiscoveryContext,
    )
    from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore
    from tldw_chatbook.Backup_Recovery.staging import stage_restore
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
    from tldw_chatbook.Persona_Visual.recovery import _Assets, recovery_adapters

    data = tmp_path / "data" / "Ada"
    data.mkdir(parents=True)
    source = tmp_path / "source"
    source.mkdir()
    database = tmp_path / "core.db"
    db = CharactersRAGDB(database, "recovery")
    try:
        _seed_persona(db, source, data)
        asset_path = (
            data
            / db.get_connection()
            .execute("SELECT storage_relpath FROM persona_visual_assets LIMIT 1")
            .fetchone()[0]
        )
    finally:
        db.close()
    selector = tmp_path / "config.toml"
    config = {
        "paths": {"data_dir": str(tmp_path / "data")},
        "general": {"users_name": "Ada"},
        "database": {"chachanotes_db_path": str(database)},
        DISCOVERY_CONTEXT_KEY: DiscoveryContext(selector, "p"),
    }
    entries = (
        *recovery_adapters()[0].discover(config),
        StorageItem(
            "db.chachanotes.primary",
            "profile:p:db.chachanotes.primary",
            database,
            "included",
            ("profile:p:config", "profile:p:persona.assets"),
        ),
    )
    if forged_synthetic is not None:
        from dataclasses import replace

        # A valid archive digest is insufficient: these bytes disagree with the
        # referenced asset digest retained inside the real core database.
        asset_path.write_bytes(b"authentically archived but wrong persona bytes")
        entries = tuple(
            replace(
                item,
                dependencies=tuple(
                    key for key in item.dependencies if key != "profile:p:config"
                ),
            )
            for item in entries
        )

    def forge(doc):
        next(
            row
            for row in doc["directories"]
            if row["logical_id"] == "profile:p:persona.assets"
        )["synthetic"] = forged_synthetic

    archive, doc = archive_entries(
        tmp_path,
        config,
        entries,
        include_config=forged_synthetic is None,
        mutate=forge if forged_synthetic is not None else None,
    )
    new_data = tmp_path / "new-data"
    destinations = {}
    for root in (row for row in doc["directories"] if row["parent_id"] is None):
        destinations[root["logical_id"]] = (
            (tmp_path / "new-config")
            if root["logical_id"] != "profile:p:persona.assets"
            else new_data / "Local" / "persona_visual"
        )
    destinations["profile:p:paths.data_dir"] = new_data
    plan = plan_restore(
        archive,
        mode=mode,
        destinations=destinations,
        target=None if mode == "isolated" else Inventory((), True, "target", ()),
        profile_names={"p": "Local"},
    )

    def forbidden(*args):
        raise AssertionError("staging must not discover unpublished target DB")

    monkeypatch.setattr(_Assets, "discover", forbidden)
    if forged_synthetic is not None:
        with pytest.raises(
            ValueError, match="asset_digest_mismatch|invalid_synthetic_asset_root"
        ):
            stage_restore(archive, plan, tmp_path / "work", Event())
        assert not new_data.exists()
        return
    result = stage_restore(archive, plan, tmp_path / "work", Event())
    records = json.loads((result / "candidate.json").read_bytes())["artifacts"]
    asset = next(
        row
        for row in doc["files"]
        if row["relative_path"]
        == asset_path.relative_to(data / "persona_visual").as_posix()
    )
    restored = next(row for row in records if row["logical_id"] == asset["logical_id"])
    assert Path(restored["candidate"]).read_bytes() == asset_path.read_bytes()
    assert not new_data.exists()


def test_legacy_empty_root_cannot_invent_installed_ownership(tmp_path):
    from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore

    def empty(doc):
        doc["files"] = []
        doc["dependency_groups"] = []

    archive = sealed(tmp_path, mutate=empty)
    with pytest.raises(ValueError, match="producer_inventory_required"):
        plan_restore(
            archive,
            mode="isolated",
            destinations={"root": tmp_path / "new"},
            target=None,
        )


from Tests.Backup_Recovery.test_participant_lifetimes import (
    local_root as local_root,  # noqa: PLC0414
)
from Tests.Backup_Recovery.test_recovered_media import media as media  # noqa: PLC0414


@pytest.mark.parametrize("mode", ["isolated", "replace"])
def test_real_recovered_catalog_and_payload_stage_together(media, tmp_path, mode):
    from Tests.Backup_Recovery.test_recovered_media import retain
    from tldw_chatbook.Backup_Recovery.models import (
        DISCOVERY_CONTEXT_KEY,
        DiscoveryContext,
    )
    from tldw_chatbook.Backup_Recovery.recovered_media import _RecoveredAdapter
    from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore
    from tldw_chatbook.Backup_Recovery.staging import stage_restore

    store, source = media
    identity = retain(store, source)
    selector = tmp_path / "config.toml"
    config = {
        "paths": {"data_dir": str(tmp_path / "data")},
        "general": {"users_name": "Ada"},
        DISCOVERY_CONTEXT_KEY: DiscoveryContext(selector, "p"),
    }
    archive, doc = archive_entries(
        tmp_path, config, _RecoveredAdapter(store.root).discover(config)
    )
    new_data = tmp_path / "new-data"
    destinations = {
        row["logical_id"]: (
            tmp_path / "new-config"
            if row.get("synthetic")
            else new_data / "Local" / "recovered_media"
        )
        for row in doc["directories"]
        if row["parent_id"] is None
    }
    destinations["profile:p:paths.data_dir"] = new_data
    plan = plan_restore(
        archive,
        mode=mode,
        destinations=destinations,
        target=None if mode == "isolated" else Inventory((), True, "target", ()),
        profile_names={"p": "Local"},
    )
    result = stage_restore(archive, plan, tmp_path / "work", Event())
    records = json.loads((result / "candidate.json").read_bytes())["artifacts"]
    payload = next(
        row for row in records if Path(row["destination"]).name == identity + ".payload"
    )
    assert Path(payload["candidate"]).read_bytes() == source.read_bytes()
    assert not new_data.exists()


@pytest.mark.parametrize("refuse", [False, True])
def test_staging_receipt_observes_complete_descriptor_before_return(tmp_path, refuse):
    from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore
    from tldw_chatbook.Backup_Recovery.staging import stage_restore

    archive = sealed(tmp_path)
    plan = plan_restore(
        archive, mode="isolated", destinations={"root": tmp_path / "new"}, target=None
    )
    observed = []

    class Receipt:
        def record_candidate(self, stage, actual_plan, actual_archive):
            descriptor = json.loads((stage / "candidate.json").read_bytes())
            observed.append((actual_plan, actual_archive, descriptor["archive_digest"]))
            if refuse:
                raise ValueError("receipt_refused")

    if refuse:
        with pytest.raises(ValueError, match="receipt_refused"):
            stage_restore(archive, plan, tmp_path / "work", Event(), journal=Receipt())
        assert not list((tmp_path / "work").iterdir())
    else:
        assert stage_restore(
            archive, plan, tmp_path / "work", Event(), journal=Receipt()
        ).exists()
    assert observed == [(plan, archive, archive.digest)]


@pytest.mark.parametrize(
    "owner_id,leaf,location",
    [
        ("runtime.event_state", "tldw_chatbook_event_state.db", "data"),
        ("db.agent_runs", "tldw_chatbook_agent_runs.db", "core"),
        ("mcp.permissions", "mcp_permissions.json.bak", "data"),
        ("runtime.source_state", "runtime_policy.json", "config"),
        ("workspaces.change_tracking", "change_review", "data"),
    ],
)
@pytest.mark.parametrize("wrong", [False, True])
def test_installed_simple_selectors_are_validated_without_discovery(
    tmp_path, monkeypatch, owner_id, leaf, location, wrong
):
    from types import SimpleNamespace

    from tldw_chatbook.Backup_Recovery.owner_registry import install_adapters
    from tldw_chatbook.Backup_Recovery.restore_plan import RestorePlan
    from tldw_chatbook.Backup_Recovery.staging import _config_targets

    owners = {owner.owner_id: owner for owner in install_adapters()}
    owner = owners[owner_id]

    def forbidden(*args):
        raise AssertionError("no target discovery")

    monkeypatch.setattr(type(owner), "discover", forbidden)
    config_target = tmp_path / "config" / "config.toml"
    data = {
        "paths": {"data_dir": str(tmp_path / "data")},
        "general": {"users_name": "Local"},
        "database": {"chachanotes_db_path": str(tmp_path / "database" / "core.db")},
    }
    base = {
        "config": config_target.parent,
        "data": tmp_path / "data" / "Local",
        "core": tmp_path / "database",
    }[location]
    if owner_id == "db.agent_runs":
        leaf = owner.leaf
    destination = base / leaf
    if wrong:
        destination = tmp_path / "wrong" / leaf
    logical = "profile:p:" + owner_id
    payload = SimpleNamespace(logical_id=logical, owner_id=owner_id, root_id="root")
    root = SimpleNamespace(logical_id="root", synthetic=True)
    doc = SimpleNamespace(files=(payload,), directories=(root,))
    plan = RestorePlan(
        "digest",
        "isolated",
        ((logical, destination),),
        (),
        (),
        "fingerprint",
        (("root", destination.parent),),
    )
    if wrong:
        with pytest.raises(ValueError, match="owner_relocation_unverified"):
            _config_targets(data, "p", config_target, doc, plan, owners)
    else:
        _config_targets(data, "p", config_target, doc, plan, owners)


def test_partial_selection_plans_only_credentials_for_selected_payloads(
    tmp_path, monkeypatch
):
    from Tests.Backup_Recovery.test_archive_reader import manifest
    from tldw_chatbook.Backup_Recovery import archive_reader, credentials
    from tldw_chatbook.Backup_Recovery.archive_models import SealedArchive
    from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore
    from tldw_chatbook.Backup_Recovery.staging import stage_restore

    values = {
        name: json.dumps(
            {"targets": [{"server_id": name, "auth_reference": "keyring:api_key"}]}
        ).encode()
        for name in ("selected", "other")
    }
    records = [
        {
            "id": hashlib.sha256(name.encode()).hexdigest(),
            "kind": "server",
            "file": "payload/" + name,
            "server_id": name,
            "purpose": "api_key",
            "remappable": True,
            "status": "captured",
            "value": "fixture-secret-" + name,
        }
        for name in values
    ]
    material = json.dumps(
        {"version": 1, "mode": "include", "records": records}
    ).encode()
    doc = manifest(values["selected"])
    doc["credential_policy"] = "include"
    doc["consistency"] = "partial"
    doc["owners"] = [
        {"owner_id": "mcp.targets", "schema_version": 1, "capabilities": []},
        {"owner_id": "recovery.credentials", "schema_version": 1, "capabilities": []},
    ]
    template = doc["files"][0]
    directory = doc["directories"][0]
    payloads = {**values, "credentials": material}
    doc["directories"] = [
        {**directory, "logical_id": name, "root_id": name, "synthetic": True}
        for name in payloads
    ]
    doc["files"] = [
        {
            **template,
            "logical_id": name + "-file",
            "root_id": name,
            "parent_id": name,
            "owner_id": "recovery.credentials"
            if name == "credentials"
            else "mcp.targets",
            "relative_path": "credential-recovery.json"
            if name == "credentials"
            else "mcp_server_targets.json",
            "payload": "payload/credential-recovery.json"
            if name == "credentials"
            else "payload/" + name,
            "size": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
        }
        for name, content in payloads.items()
    ]
    doc["dependency_groups"] = [
        {"group_id": name, "members": [name, name + "-file"], "complete": True}
        for name in payloads
    ]
    private = tmp_path / "sealed"
    private.mkdir(mode=0o700)
    path = private / "decrypted.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps(doc))
        for row in doc["files"]:
            archive.writestr(row["payload"], payloads[row["root_id"]])
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    archive = SealedArchive(
        path,
        digest,
        archive_reader._inspect(path, ArchiveLimits(), True, Event(), digest),
    )
    reads = []
    monkeypatch.setattr(credentials, "_credential_store", lambda: object())

    def read_scope(record, store):
        reads.append(record["server_id"])
        return record["value"]

    monkeypatch.setattr(credentials, "_read_scope", read_scope)
    plan = plan_restore(
        archive,
        mode="isolated",
        destinations={"selected": tmp_path / "new"},
        target=None,
    )
    result = stage_restore(archive, plan, tmp_path / "work", Event())
    descriptor = json.loads((result / "candidate.json").read_bytes())
    assert set(descriptor["credential_scopes"]) == {records[0]["id"]}
    assert reads == ["selected"]
    assert (
        json.loads((result / "credential-recovery.json").read_bytes())["records"]
        == records[:1]
    )


@pytest.mark.parametrize("mode", ["isolated", "replace"])
@pytest.mark.parametrize(
    "owner_id", ["eval.definitions", "tts.voices", "agents.history"]
)
def test_known_deferred_owners_preserve_bytes_at_new_roots_with_setup_issue(
    tmp_path, mode, owner_id
):
    from tldw_chatbook.Backup_Recovery.models import (
        DISCOVERY_CONTEXT_KEY,
        DiscoveryContext,
    )
    from tldw_chatbook.Backup_Recovery.restore_plan import plan_restore
    from tldw_chatbook.Backup_Recovery.staging import stage_restore

    source = tmp_path / "retained.yaml"
    source.write_bytes(b"retained: value\n")
    config = {
        "general": {"users_name": "Old"},
        DISCOVERY_CONTEXT_KEY: DiscoveryContext(tmp_path / "config.toml", "p"),
    }
    item = StorageItem(
        owner_id, "profile:p:" + owner_id, source, "included", ("profile:p:config",)
    )
    archive, doc = archive_entries(tmp_path, config, (item,))
    roots = {row["root_id"]: row["owner_id"] for row in doc["files"]}
    destinations = {
        key: tmp_path / ("new-config" if owner == "config" else "inert-owner")
        for key, owner in roots.items()
    }
    destinations["profile:p:paths.data_dir"] = tmp_path / "new-data"
    plan = plan_restore(
        archive,
        mode=mode,
        destinations=destinations,
        target=None if mode == "isolated" else Inventory((), True, "target", ()),
        profile_names={"p": "Local"},
    )
    stage = stage_restore(archive, plan, tmp_path / "work", Event())
    descriptor = json.loads((stage / "candidate.json").read_bytes())
    assert "owner_setup_required:" + owner_id in descriptor["issues"]
    row = next(
        row for row in descriptor["artifacts"] if row["logical_id"] == item.logical_id
    )
    assert Path(row["candidate"]).read_bytes() == source.read_bytes()
    assert not (tmp_path / "inert-owner").exists()
