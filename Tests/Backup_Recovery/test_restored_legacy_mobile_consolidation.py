"""Legacy ``--serve`` history stays usable, once, after a restore elsewhere.

TASK-48951: the old database names each run folder by its original absolute path,
while a restore puts those folders in an inert review folder. The one-time claim
of a finished consolidation stays beside its source and is never in a backup.
"""

import hashlib
import json
import os
import sqlite3
from contextlib import closing
from types import SimpleNamespace

import pytest

from Tests.Backup_Recovery.test_home_citation_retirement import _run

_SCRIPT = r'''
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

from Tests import network_guard

network_guard.install()
import keyring
from keyring.backends.null import Keyring

keyring.set_keyring(Keyring())
from tldw_chatbook.Backup_Recovery import credentials, mobile_restored_run_files
from tldw_chatbook.Backup_Recovery.inventory import read_profile_config
from tldw_chatbook.Backup_Recovery.profile_catalog import ProfileCatalog
from tldw_chatbook.Backup_Recovery.profile_paths import (
    canonical_console_paths,
    legacy_mobile_dir,
    user_data_dir,
)
from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService
from tldw_chatbook.runtime_policy.server_credentials import KeyringServerCredentialStore

credential_store = KeyringServerCredentialStore(keyring_backend=Keyring())
credentials._credential_store = lambda: credential_store

# A separate process, so that no fixture connection outlives the seeding.
SEED = """
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from Tests import network_guard
network_guard.install()
from Tests.Backup_Recovery.test_capture_service import _populate_required_dependencies
from Tests.Backup_Recovery.test_mobile_owning_transactions import _small_native_seed
from Tests.Backup_Recovery.mobile_consolidation_fixture import _reconstruct_legacy_stores
from tldw_chatbook.Agents.run_log import RunLogWriter
from tldw_chatbook.Backup_Recovery.capture_service import preview_capture
from tldw_chatbook.Backup_Recovery.inventory import read_profile_config
from tldw_chatbook.Backup_Recovery.mobile_consolidation import CanonicalConsoleStores
from tldw_chatbook.Backup_Recovery.profile_paths import legacy_mobile_dir
from tldw_chatbook.DB.Evals_DB import EvalsDB
from tldw_chatbook.DB.Library_Collections_DB import LibraryCollectionsDB
from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
from tldw_chatbook.Scheduling.db.scheduled_tasks_db import ScheduledTasksDB
source, project = map(Path, sys.argv[1:])
profile = preview_capture((source,), options={'allow_partial': True})
_populate_required_dependencies(profile)
paths = {item.logical_id.split(':', 2)[-1]: item.path for item in profile.items}
for owner, store in (
    ('db.evals', EvalsDB), ('db.library_collections', LibraryCollectionsDB),
    ('db.subscriptions', SubscriptionsDB), ('db.scheduled_tasks', ScheduledTasksDB)):
    store(paths[owner], 'backup-fixture').close()
mobile = legacy_mobile_dir(read_profile_config(source))
stores = CanonicalConsoleStores(
    mobile / 'chat.db', mobile / 'workspaces.db', mobile / 'runs.db')
_small_native_seed(stores, legacy=True)
with closing(sqlite3.connect(stores.run_path)) as connection:
    run = connection.execute("SELECT id FROM agent_runs").fetchone()[0]
    connection.execute(
        "INSERT INTO change_snapshots(run_id,root,baseline_sha,end_sha,tracking_error,"
        "kind,created_at) VALUES(?,?,?,?,'Tracking failed','turn','2026-10-25T00:00:00Z')",
        (run, str(project), 'a' * 40, 'b' * 40))
    connection.commit()
writer = RunLogWriter(root=project, dir_name='.agent-runs', segment_bytes=65536,
                      max_record_bytes=32768)
writer.bind(run)
assert writer.append(run_id=run, kind='primary', type='model',
                     content='Original native frame') is not None
writer.close()
assert not network_guard.blocked_attempts()
"""


def query(path, sql):
    with closing(sqlite3.connect(path)) as connection:
        return connection.execute(sql).fetchall()


def digests(folder):
    return {
        str(path.relative_to(folder)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


def imported_logs(data):
    """The run logs that consolidation published with the seeded frame."""
    return [
        path
        for path in (user_data_dir(data) / "agent_history").rglob("logs.*.txt")
        if "Original native frame" in path.read_text(encoding="utf-8")
    ]


PASSWORD = b"test-private-mobile-rollback"


def succeeded(operation):
    result = service.wait(operation)
    assert result["state"] == "succeeded", dict(result)
    return result


def inspected(archive):
    inspection = service.start_inspection(archive, password=None)
    succeeded(inspection)
    return inspection, service.summary(inspection)["profile_ids"][0]


def restore_copy(archive, name):
    inspection, profile = inspected(archive)
    restores = Path.home() / name
    restores.mkdir(mode=0o700)
    plan = service.preview_restore(
        inspection,
        mode="isolated",
        profile_bases={profile: restores / "copy"},
        external_destinations={},
        target=None,
        profile_names={profile: name},
    )
    result = succeeded(service.start_restore(inspection, plan))
    return ProfileCatalog(service.control_root).resolve(
        result["result"]["profile_id"]
    )[0]


def replace(archive, config):
    inspection, profile = inspected(archive)
    setup = Path.home() / "setup"
    setup.mkdir(mode=0o700)
    plan = service.preview_restore(
        inspection,
        mode="replace",
        profile_bases={},
        target_configs={profile: config},
        external_destinations={},
        profile_names={},
        setup_parent=setup,
        target=service.preview_backup((config,), options={}),
    )
    succeeded(service.start_restore(inspection, plan, rollback_password=PASSWORD))


def back_up(config, name):
    # The defaults leave credentials out, so a restored copy has no citation key.
    preview = service.preview_backup((config,), options={})
    assert preview.complete, [
        (item.owner, str(item.path), item.status)
        for item in preview.items
        if item.status in {"unsupported", "missing_required", "unavailable"}
    ]
    archive = Path.home() / f"{name}.tldw-backup.zip"
    succeeded(
        service.start_backup(
            (config,), preview.scope_digest, archive, options={}, password=None
        )
    )
    return archive


def issues(config):
    preview = service.preview_mobile_consolidation(config, config)
    assert preview.has_data
    return preview.issues


def consolidate(config):
    data = read_profile_config(config)
    legacy = legacy_mobile_dir(data)
    before = digests(legacy)
    chats = len(query(canonical_console_paths(data)[0], "SELECT id FROM conversations"))
    preview = service.preview_mobile_consolidation(config, config)
    assert preview.has_data
    assert not preview.issues, preview.issues
    # The consolidation reads the restore record under its own read allowance.
    mobile_restored_run_files._committed_restore.cache_clear()
    succeeded(
        service.start_mobile_consolidation(
            preview,
            destination_confirmed=True,
            rollback_password=PASSWORD,
        )
    )
    after = len(query(canonical_console_paths(data)[0], "SELECT id FROM conversations"))
    assert after == chats + 1
    assert len(imported_logs(data)) == 1
    assert digests(legacy) == before


mode = sys.argv[1]
source = Path(os.environ["TLDW_CONFIG_PATH"])
data = Path(os.environ["XDG_DATA_HOME"]) / "fixture"
project = Path.home() / "old-project"
for folder in (data, project):
    folder.mkdir(mode=0o700)
source.write_text(
    '[general]\nusers_name="fixture"\n[paths]\ndata_dir=' + json.dumps(str(data)) + "\n"
)
source.chmod(0o600)
service = RecoveryService(Path.home() / "recovery-control")
try:
    seeded = subprocess.run(
        [sys.executable, "-c", SEED, str(source), str(project)],
        capture_output=True,
        text=True,
    )
    assert seeded.returncode == 0, seeded.stderr[-4000:]
    if mode == "moved":
        config = restore_copy(back_up(source, "legacy"), "restored")
        # Another computer does not have the folders which the runs.db names.
        shutil.rmtree(project)
        preview = service.preview_mobile_consolidation(config, config)
        assert not preview.issues, preview.issues
        # A lost review folder is noticed, not skipped.
        (inert,) = (config.parent.parent / "inert").iterdir()
        inert.rename(inert.with_name("away"))
        assert issues(config) == ("mobile_missing_file_dependency",)
        inert.with_name("away").rename(inert)
        # A folder that only shares the old path is not this history's source.
        (project / ".agent-runs" / "unrelated").mkdir(mode=0o700, parents=True)
        (project / ".agent-runs" / "unrelated" / "logs.0001.txt").write_text("{}")
        # The restored profile can also be backed up completely.
        back_up(config, "again")
        consolidate(config)
    elif mode == "replaced":
        replace(back_up(source, "legacy"), source)
        # The old folder itself is registered with this computer's profile.
        for run in (project / ".agent-runs").iterdir():
            shutil.rmtree(run) if run.is_dir() else run.unlink()
        consolidate(source)
    else:
        consolidate(source)
        config = restore_copy(back_up(source, "consolidated"), "restored")
        assert issues(config) == ("mobile_source_already_imported",)
    assert not network_guard.blocked_attempts()
finally:
    service.close()
print("retired and reopened")
'''


# The child bounds itself (``_run``, four times ``timeout``); this only has to
# outlast it.
@pytest.mark.timeout(2000)
@pytest.mark.parametrize("mode", ["moved", "replaced", "consolidated"])
def test_restored_legacy_history_is_imported_whole_and_once(tmp_path, mode):
    _run(tmp_path, mode, "success", script=_SCRIPT, timeout=450)


LEGACY_RUNS = "profile:p:db.agent_runs:legacy-mobile"
RUN_FILES = "profile:p:agents.history:"


@pytest.fixture
def restores(tmp_path, monkeypatch):
    """Restores with real plan, manifest and digests; the journal itself is a stub."""
    from tldw_chatbook.Backup_Recovery import mobile_restored_run_files as lookup
    from tldw_chatbook.Backup_Recovery.journal import observe_artifact

    root = tmp_path.resolve()
    selector, runs = root / "config.toml", root / "mobile" / "runs.db"
    logs, other = root / "inert" / "logs", root / "inert" / "other"
    for folder in (logs / "run", other):
        folder.mkdir(parents=True)
    (logs / "run" / "logs.0001.txt").write_text("{}")
    paths = {
        LEGACY_RUNS: runs,
        RUN_FILES + "logs": logs,
        RUN_FILES + "logs-run": logs / "run",
        RUN_FILES + "logs-run-1": logs / "run" / "logs.0001.txt",
        RUN_FILES + "other": other,
    }
    unused = {RUN_FILES + "absent": "unused"}
    journals, association = {}, {}

    def add(name, paths=paths, extra=unused, last="committed", undoes=None):
        """Record one more restore, which becomes the profile's newest."""
        folder = root / f"operation-{name}"
        folder.mkdir(mode=0o700)
        plan = {
            "restore": [[key, str(path)] for key, path in paths.items()],
            "local_snapshot": {"operation_id": undoes} if undoes else None,
        }
        statuses = dict.fromkeys(paths, "included") | extra
        manifest = {
            "producer_inventory": [
                {"logical_id": key, "owner_id": key.split(":")[2], "status": status}
                for key, status in statuses.items()
            ]
        }
        for leaf, value in (
            ("000000.json", {"operation_id": name}),
            ("restore-plan.json", plan),
            ("verified-manifest.json", manifest),
        ):
            (folder / leaf).write_text(json.dumps(value))
            (folder / leaf).chmod(0o600)
        os.utime(folder / "000000.json", (len(journals), len(journals)))
        observed = observe_artifact(folder / "restore-plan.json")
        receipt = {
            "local_plan": observed,
            "stage": observed,
            "descriptor": observed,
            "archive_digest": "0" * 64,
            "manifest_digest": hashlib.sha256(
                (folder / "verified-manifest.json").read_bytes()
            ).hexdigest(),
            "plan_digest": "0" * 64,
        }
        journals[name] = SimpleNamespace(
            root=folder,
            _parse_records=lambda _parent, **_: [
                SimpleNamespace(event="candidate_staged", evidence=receipt),
                SimpleNamespace(event=last, evidence={}),
            ],
        )
        association.update(
            selector=str(selector),
            activation={"store_root": str(root / "activation"), "operation_id": name},
        )
        return folder

    monkeypatch.setattr(lookup, "_journal", lambda _root, name: journals[name])
    monkeypatch.setattr(
        lookup.bootstrap, "_control_records", lambda _root: ([], [], [association])
    )
    lookup._committed_restore.cache_clear()
    yield SimpleNamespace(
        add=add,
        paths=paths,
        logs=logs,
        other=other,
        find=lambda config=selector, path=runs: lookup.restored_run_roots(config, path),
    )
    lookup._committed_restore.cache_clear()


def test_a_consolidation_can_read_but_not_write_another_operation(
    tmp_path, monkeypatch
):
    from tldw_chatbook.Backup_Recovery import mobile_journal_frame
    from tldw_chatbook.Backup_Recovery.journal import Journal

    own, restore = Journal(tmp_path, "own"), Journal(tmp_path, "restore")
    frame = SimpleNamespace(journal=own, parent=None, check=lambda: None)
    monkeypatch.setattr(mobile_journal_frame._local, "frame", frame, raising=False)
    with restore._locked(exclusive=False) as parent:
        assert restore._records(parent) == []
    changed = pytest.raises(ValueError, match="mobile_journal_frame_changed")
    with changed, restore._locked(exclusive=True):
        pass
    # A second object for the operation that already holds its lock.
    held_again = Journal(tmp_path, "own")
    held_again.root = tmp_path / "another-spelling"
    with changed, held_again._locked(exclusive=False):
        pass


def test_run_folders_come_from_the_restore_that_placed_the_database(restores):
    restores.add("first")
    assert restores.find() == (restores.logs, restores.other)
    # Another profile, and a runs.db which that restore did not bring back.
    assert restores.find(config=restores.logs) is None
    assert restores.find(path=restores.logs) is None


@pytest.mark.parametrize(
    "later",
    [
        {"paths": {"profile:p:db.prompts:main": "/elsewhere"}},
        {"last": "rolled_back"},
        {"undoes": "elsewhere"},
    ],
    ids=["other_data", "undone", "later_rollback"],
)
def test_a_later_replacement_does_not_hide_the_restored_run_files(restores, later):
    restores.add("first")
    restores.add("second", **later)
    assert restores.find() == (restores.logs, restores.other)


def test_a_later_rollback_also_passes_over_the_replacement_it_undid(restores):
    without_run_files = {LEGACY_RUNS: restores.paths[LEGACY_RUNS]}
    restores.add("first")
    restores.add("second", paths=without_run_files, extra={RUN_FILES + "x": "unused"})
    assert restores.find() == ()
    restores.add("third", undoes="second")
    assert restores.find() == (restores.logs, restores.other)
    restores.add("fourth", undoes="third")
    assert restores.find() == ()


@pytest.mark.parametrize("record", ["[]", "{}"])
def test_an_unreadable_earlier_operation_is_refused(restores, record):
    (restores.add("first") / "000000.json").write_text(record)
    restores.add("second", last="rolled_back")
    with pytest.raises(ValueError, match="journal_record_invalid"):
        restores.find()


def test_an_undone_restore_leaves_the_original_folders_in_charge(restores):
    restores.add("only", last="rolled_back")
    assert restores.find() is None


def test_another_profile_of_the_archive_does_not_matter(restores):
    foreign = "profile:q:agents.history:"
    restores.add(
        "both",
        paths=restores.paths | {foreign + "logs": restores.logs.parent / "gone"},
        extra={foreign + "lost": "missing_required"},
    )
    assert restores.find() == (restores.logs, restores.other)


@pytest.mark.parametrize(
    "damage", ["incomplete", "no_inventory", "folder", "one_file", "manifest", "plan"]
)
def test_restore_without_every_run_file_is_refused(restores, damage):
    extra = {RUN_FILES + "lost": "missing_required"} if damage == "incomplete" else {}
    paths = {LEGACY_RUNS: restores.paths[LEGACY_RUNS]}
    folder = restores.add(
        "only", paths=paths if damage == "no_inventory" else restores.paths, extra=extra
    )
    if damage == "folder":
        restores.other.rmdir()
    elif damage == "one_file":
        (restores.logs / "run" / "logs.0001.txt").unlink()
    elif damage in {"manifest", "plan"}:
        leaf = {"manifest": "verified-manifest.json", "plan": "restore-plan.json"}
        path = folder / leaf[damage]
        path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="mobile_restored|_changed"):
        restores.find()


@pytest.mark.parametrize(
    ("store", "domain", "legacy", "table", "refused"),
    [
        ("chat_path", "conversation", "chat.db", "conversations", True),
        ("workspace_path", "workspace", "workspaces.db", "workspace_records", True),
        ("run_path", "run", "runs.db", "agent_runs", True),
        # Every profile has the built-in workspace, so it proves no earlier import.
        ("workspace_path", "workspace", None, "workspace-default", False),
        ("chat_path", "conversation", None, "some-other-history", False),
    ],
)
def test_import_receipts_refuse_only_the_history_they_name(
    tmp_path, store, domain, legacy, table, refused
):
    from Tests.Backup_Recovery.mobile_consolidation_fixture import (
        seed_canonical_console,
        seed_legacy_mobile,
    )
    from tldw_chatbook.Backup_Recovery.mobile_consolidation import (
        CanonicalConsoleStores,
        preview_mobile_consolidation,
    )
    from tldw_chatbook.Backup_Recovery.models import _TraceReadBudget
    from tldw_chatbook.DB.mobile_consolidation_receipts import _encode

    source = tmp_path / "mobile"
    seed_legacy_mobile(source)
    stores = CanonicalConsoleStores(
        *(tmp_path / "canonical" / name for name in ("chat.db", "ws.db", "runs.db"))
    )
    seed_canonical_console(stores)
    assert preview_mobile_consolidation(source, stores).issues == ()
    original = table
    if legacy is not None:
        key = "workspace_id" if domain == "workspace" else "id"
        with closing(sqlite3.connect(source / legacy)) as connection:
            (original,) = connection.execute(
                f"SELECT {key} FROM {table} WHERE {key}!='workspace-default'"
            ).fetchone()
    identity = {"domain": domain, "original": original, "mapped": "new-id"}
    child = {"version": 1, "kind": "identity", "data": identity}
    with closing(sqlite3.connect(getattr(stores, store))) as connection:
        connection.execute(
            "INSERT INTO mobile_consolidation_batches"
            "(operation_id,source_fingerprint,batch_key,mapping_json,committed_at)"
            " VALUES('earlier',?,'entry',?,'2026-10-25')",
            ("1" * 64, _encode(child, _TraceReadBudget())),
        )
        connection.commit()
    issues = preview_mobile_consolidation(source, stores).issues
    assert issues == (("mobile_source_already_imported",) if refused else ())
