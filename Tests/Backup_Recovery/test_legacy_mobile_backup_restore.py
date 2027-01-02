"""A profile with old ``--serve`` history survives backup and both restore modes.

TASK-48474: legacy mobile stores are older than the profile's own databases, and
consolidation accepts them only at their own schema version and location.
"""

import pytest

from Tests.Backup_Recovery.test_home_citation_retirement import _run

_ROUND_TRIP = r'''
import json
import os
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
from tldw_chatbook.Backup_Recovery import credentials
from tldw_chatbook.Backup_Recovery.inventory import read_profile_config
from tldw_chatbook.Backup_Recovery.mobile_consolidation import preview_selected_mobile
from tldw_chatbook.Backup_Recovery.profile_catalog import ProfileCatalog
from tldw_chatbook.Backup_Recovery.profile_paths import (
    canonical_console_paths,
    legacy_mobile_dir,
)
from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService
from tldw_chatbook.runtime_policy.server_credentials import KeyringServerCredentialStore

credential_store = KeyringServerCredentialStore(keyring_backend=Keyring())
credentials._credential_store = lambda: credential_store

# A separate process, so that no fixture connection outlives the seeding.
SEED = """
import sqlite3
import sys
from pathlib import Path
from Tests import network_guard
network_guard.install()
from Tests.Backup_Recovery.mobile_consolidation_fixture import seed_legacy_mobile
from Tests.Backup_Recovery.test_capture_service import _populate_required_dependencies
from tldw_chatbook.Backup_Recovery.capture_service import preview_capture
from tldw_chatbook.Backup_Recovery.inventory import read_profile_config
from tldw_chatbook.Backup_Recovery.profile_paths import legacy_mobile_dir
source = Path(sys.argv[1])
_populate_required_dependencies(preview_capture((source,), options={'allow_partial': True}))
mobile = legacy_mobile_dir(read_profile_config(source))
seed_legacy_mobile(mobile)
# An old note's file location is history only: no file belongs to this backup.
with sqlite3.connect(mobile / 'chat.db') as connection:
    connection.execute(
        "INSERT INTO notes(id,title,content,client_id,file_path_on_disk,sync_root_folder)"
        " VALUES('old-note','Old','Text','mobile-fixture','/gone/old.md','/gone')")
connection.close()
assert not network_guard.blocked_attempts()
"""
LEGACY = {"chat.db": 81, "workspaces.db": 8, "runs.db": 25}


def query(path, sql):
    with closing(sqlite3.connect(path)) as connection:
        return connection.execute(sql).fetchall()


def version(path):
    chat = query(path, "SELECT 1 FROM sqlite_schema WHERE name='db_schema_version'")
    table = "db_schema_version" if chat else "schema_version"
    return query(path, "SELECT MAX(version) FROM " + table)[0][0]


def check_profile(config):
    data = read_profile_config(config)
    mobile = legacy_mobile_dir(data)
    assert {leaf: version(mobile / leaf) for leaf in LEGACY} == LEGACY
    assert query(mobile / "chat.db", "SELECT file_path_on_disk FROM notes") == [
        ("/gone/old.md",)
    ]
    assert [version(path) for path in canonical_console_paths(data)] == CURRENT
    preview = preview_selected_mobile(config, config)
    assert preview.has_data
    assert ("chat.db", "messages", 3) in preview.counts
    assert not preview.issues, preview.issues


mode = sys.argv[1]
source = Path(os.environ["TLDW_CONFIG_PATH"])
data = Path(os.environ["XDG_DATA_HOME"]) / "fixture"
data.mkdir(mode=0o700)
source.write_text(
    '[general]\nusers_name="fixture"\n[paths]\ndata_dir=' + json.dumps(str(data)) + "\n"
)
source.chmod(0o600)
service = RecoveryService(Path.home() / "recovery-control")


def succeeded(operation):
    result = service.wait(operation)
    assert result["state"] == "succeeded", dict(result)
    return result


try:
    # A replacement needs a complete archive; the fixture fills only these groups.
    groups = ("conversations", "workspaces") if mode == "replace" else None
    options = {"data_groups": groups} if groups else {"allow_partial": True}
    seeded = subprocess.run(
        [sys.executable, "-c", SEED, str(source)], capture_output=True, text=True
    )
    assert seeded.returncode == 0, seeded.stderr[-4000:]
    CURRENT = [
        version(path) for path in canonical_console_paths(read_profile_config(source))
    ]
    check_profile(source)
    preview = service.preview_backup((source,), options=options)
    archive = Path.home() / "legacy.tldw-backup.zip"
    succeeded(
        service.start_backup(
            (source,), preview.scope_digest, archive, options=options, password=None
        )
    )
    inspection = service.start_inspection(archive, password=None)
    succeeded(inspection)
    profile = service.summary(inspection)["profile_ids"][0]
    if mode == "isolated":
        restores = Path.home() / "restores"
        restores.mkdir(mode=0o700)
        plan = service.preview_restore(
            inspection,
            mode="isolated",
            profile_bases={profile: restores / "copy"},
            external_destinations={},
            target=None,
            profile_names={profile: "Restored"},
        )
        result = succeeded(service.start_restore(inspection, plan))
        config, _ = ProfileCatalog(service.control_root).resolve(
            result["result"]["profile_id"]
        )
        check_profile(config)
        check_profile(source)
    else:
        with closing(
            sqlite3.connect(legacy_mobile_dir(read_profile_config(source)) / "chat.db")
        ) as connection:
            connection.execute("UPDATE conversations SET title='after backup'")
            connection.commit()
        setup = Path.home() / "setup"
        setup.mkdir(mode=0o700)
        plan = service.preview_restore(
            inspection,
            mode="replace",
            profile_bases={},
            target_configs={profile: source},
            external_destinations={},
            profile_names={},
            setup_parent=setup,
            target=service.preview_backup((source,), options={}),
            data_groups=groups,
        )
        succeeded(
            service.start_restore(inspection, plan, rollback_password=b"safety-password")
        )
        check_profile(source)
        chat = legacy_mobile_dir(read_profile_config(source)) / "chat.db"
        assert not query(chat, "SELECT 1 FROM conversations WHERE title='after backup'")
    assert not network_guard.blocked_attempts()
finally:
    service.close()
print("retired and reopened")
'''


# The child bounds itself (``_run``, four times ``timeout``); this only has to
# outlast it. The replacement took 720 s at a load of 100.
@pytest.mark.timeout(2000)
@pytest.mark.parametrize("mode", ["isolated", "replace"])
def test_legacy_mobile_history_survives_backup_and_restore(tmp_path, mode):
    _run(tmp_path, mode, "success", script=_ROUND_TRIP, timeout=450)


def test_two_current_databases_of_one_owner_with_different_versions_are_refused(
    tmp_path, monkeypatch
):
    """Only the fixed legacy mobile declarations may differ from their owner."""
    from threading import Event

    from Tests.Backup_Recovery.mobile_consolidation_fixture import (
        _reconstruct_predecessor,
    )
    from Tests.Backup_Recovery.test_capture_service import (
        _populate_required_dependencies,
    )
    from tldw_chatbook.Backup_Recovery import bootstrap, owner_registry
    from tldw_chatbook.Backup_Recovery.capture import CaptureReviewRequired
    from tldw_chatbook.Backup_Recovery.capture_service import capture, preview_capture
    from tldw_chatbook.DB.recovery_operations import _workspace_catalog

    monkeypatch.setattr(
        bootstrap, "default_bootstrap_root", lambda: tmp_path / "bootstrap"
    )
    monkeypatch.setattr(owner_registry, "_adapters", {})
    options = {"allow_partial": True, "staging_parent": tmp_path}
    configs = []
    for name in ("one", "two"):
        config = tmp_path / name / "config.toml"
        config.parent.mkdir(mode=0o700)
        config.write_text(
            f'[general]\nusers_name="{name}"\n'
            f'[paths]\ndata_dir="{tmp_path / name / "data"}"\n'
        )
        config.chmod(0o600)
        preview = preview_capture((config,), options=options)
        _populate_required_dependencies(preview)
        configs.append(config)
    workspaces = next(
        item.path
        for item in preview.items
        if item.owner == "db.workspaces" and item.logical_id.endswith(":db.workspaces")
    )
    _reconstruct_predecessor(
        workspaces, next(sql for v, sql in _workspace_catalog()[0] if v == 10), 10
    )
    preview = preview_capture(tuple(configs), options=options)
    with pytest.raises(CaptureReviewRequired) as refused:
        capture(
            tuple(configs),
            preview.scope_digest,
            tmp_path / "mixed.tldw-backup.zip",
            options=options,
            cancel=Event(),
        )
    assert refused.value.issues == ("mixed_owner_schema_versions",)
