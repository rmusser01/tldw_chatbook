"""A later rollback works after a Replace restored agent run files.

A restored run file goes to an ``inert-...`` review folder outside the profile,
and restored legacy mobile history creates the profile's ``mobile`` folder. The
``*-sandbox`` cases replace a different profile that has its own ``tool_sandbox``.
"""

import pytest

from Tests.Backup_Recovery.test_home_citation_retirement import _run

_SCRIPT = r'''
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
from tldw_chatbook.Backup_Recovery import bootstrap, credentials
from tldw_chatbook.Backup_Recovery.inventory import read_profile_config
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
import sys
from pathlib import Path
from Tests import network_guard
network_guard.install()
from Tests.Backup_Recovery.mobile_consolidation_fixture import seed_legacy_mobile
from Tests.Backup_Recovery.test_capture_service import _populate_required_dependencies
from tldw_chatbook.Backup_Recovery.capture_service import preview_capture
from tldw_chatbook.Backup_Recovery.inventory import read_profile_config
from tldw_chatbook.Backup_Recovery.profile_paths import legacy_mobile_dir, user_data_dir
from tldw_chatbook.Chat.console_semantic_revision import install_semantic_coordination
install_semantic_coordination()
config = Path(sys.argv[1])
kinds = sys.argv[2:]
data = read_profile_config(config)
if "profile" in kinds:
    _populate_required_dependencies(
        preview_capture((config,), options={'allow_partial': True}))
if "mobile" in kinds:
    seed_legacy_mobile(legacy_mobile_dir(data))
if "runs" in kinds:
    log = user_data_dir(data) / "tool_sandbox" / ".agent-runs" / "run-1" / "events.jsonl"
    log.parent.mkdir(parents=True, mode=0o700)
    log.write_text('{"event":"before"}\\n')
    log.chmod(0o600)
if "sandbox" in kinds:
    (user_data_dir(data) / "tool_sandbox").mkdir(mode=0o700)
if "used-sandbox" in kinds:
    for leaf in (KEPT, *REMOVED):
        path = user_data_dir(data) / leaf
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        path.write_text(leaf)
        path.chmod(0o600)
assert not network_guard.blocked_attempts()
"""
# The app dies with its last change still in the -wal file.
CRASH = """
import os, sqlite3, sys
connection = sqlite3.connect(sys.argv[1])
assert connection.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
connection.execute("PRAGMA wal_autocheckpoint=0")
connection.execute("UPDATE conversations SET title='written after the restore'")
connection.commit()
os._exit(0)
"""
# The target's own run files: the backup has the first folder, not the others.
KEPT = "tool_sandbox/.agent-runs/own-run/result.txt"
REMOVED = (
    ".local-command-runs/own-run/result.txt",
    "agent_history/imports/own-run/result.txt",
)
SEED = f"KEPT = {KEPT!r}\nREMOVED = {REMOVED!r}\n" + SEED
GROUPS = ("conversations", "workspaces")
LEAVES = {"chat.db", "runs.db", "workspaces.db"}
case = sys.argv[1]
control = Path.home() / "recovery-control"
service = RecoveryService(control)


def profile(name, config):
    data = Path(os.environ["XDG_DATA_HOME"]) / name
    data.mkdir(mode=0o700)
    config.parent.mkdir(mode=0o700, exist_ok=True)
    config.write_text(
        '[general]\nusers_name="fixture"\n[paths]\ndata_dir='
        + json.dumps(str(data))
        + "\n"
    )
    config.chmod(0o600)
    # A used profile has this folder. A later rollback does not yet remove one
    # that a restore created, which is not what these cases are about.
    (data / "fixture" / "chat_dicts").mkdir(parents=True, mode=0o700)
    return config


def seed(config, *kinds):
    seeded = subprocess.run(
        [sys.executable, "-c", SEED, str(config), *kinds],
        capture_output=True,
        text=True,
    )
    assert seeded.returncode == 0, seeded.stderr[-4000:]


def succeeded(operation):
    result = service.wait(operation)
    assert result["state"] == "succeeded", dict(result)
    return result


def titles(path, value=None):
    with closing(sqlite3.connect(path)) as connection:
        if value is not None:
            connection.execute("UPDATE conversations SET title=?", (value,))
            connection.commit()
        return {row[0] for row in connection.execute("SELECT title FROM conversations")}


def databases(folder):
    # Everything except the empty lock file that opening runs.db leaves behind.
    return {path.name for path in folder.glob("*")} - {".runs.db.execution.lock"}


try:
    # The app runs on the profile that is restored.
    source = target = profile("fixture", Path(os.environ["TLDW_CONFIG_PATH"]))
    if case in {"other-profile", "empty-sandbox", "used-sandbox"}:
        source = profile("other", Path.home() / "other-config" / "config.toml")
        seed(target, "profile", *(("sandbox", case) if case != "other-profile" else ()))
    # Only these two back up a profile with legacy history.
    legacy = case in {"new-computer", "other-profile"}
    seed(source, "profile", "mobile" if legacy else "runs")
    options = {"data_groups": GROUPS}
    preview = service.preview_backup((source,), options=options)
    archive = Path.home() / "saved.tldw-backup.zip"
    succeeded(
        service.start_backup(
            (source,), preview.scope_digest, archive, options=options, password=None
        )
    )
    if case == "new-computer":
        # The same profile path, but nothing local knows about it any more.
        service.close()
        shutil.rmtree(bootstrap.default_bootstrap_root())
        shutil.rmtree(control, ignore_errors=True)
        shutil.rmtree(Path(os.environ["XDG_DATA_HOME"]) / "fixture")
        source.unlink()
        service = RecoveryService(control)
        profile("fixture", source)
        seed(source, "profile")
        # The run folder that the restored legacy history names. Without it the
        # profile is incomplete, and backup and rollback refuse (documented).
        (user_data_dir(read_profile_config(source)) / "tool_sandbox").mkdir(mode=0o700)
    elif case == "selected":
        seed(target, "mobile")
    data = read_profile_config(target)
    chat = canonical_console_paths(data)[0]
    mobile = legacy_mobile_dir(data)
    titles(chat, "after backup")
    if case == "selected":
        titles(mobile / "chat.db", "after backup")
    inspection = service.start_inspection(archive, password=None)
    succeeded(inspection)
    setup = Path.home() / "setup"
    setup.mkdir(mode=0o700)
    plan = service.preview_restore(
        inspection,
        mode="replace",
        profile_bases={},
        target_configs={service.summary(inspection)["profile_ids"][0]: target},
        external_destinations={},
        profile_names={},
        setup_parent=setup,
        target=service.preview_backup((target,), options={}),
        data_groups=GROUPS,
    )
    folder = user_data_dir(data)
    if case.endswith("-sandbox"):
        retired = {path for _, path in plan.retire if path.is_file()}
        own = {folder / leaf for leaf in (KEPT, *REMOVED)}
        assert retired & own == {path for path in own if path.exists()} - {folder / KEPT}
    replaced = succeeded(
        service.start_restore(inspection, plan, rollback_password=b"safety-password")
    )
    assert "after backup" not in titles(chat)
    assert databases(mobile) == (LEAVES if legacy else set())
    if case == "used-sandbox":
        assert (folder / KEPT).read_text() == KEPT
        assert not [leaf for leaf in REMOVED if (folder / leaf).exists()]
    if case == "selected":
        assert {path for _, path in plan.retire} >= {mobile / leaf for leaf in LEAVES}

    (review,) = setup.glob("inert-*")
    (log,) = review.rglob("events.jsonl")
    if case == "other-profile":
        shutil.rmtree(review)  # The user has finished with the restored run files.
    else:
        log.write_text("changed by the user")
        (review / "user-note.txt").write_text("added by the user")

    if case == "new-computer":
        subprocess.run([sys.executable, "-c", CRASH, mobile / "chat.db"], check=True)
        assert (mobile / "chat.db-wal").stat().st_size
    operation = replaced["result"]["journal_operation_id"]
    undo = service.preview_rollback(
        operation,
        old_password=b"safety-password",
        target=service.preview_backup((target,), options={}),
    )
    touched = {path for _, path in (*undo.restore, *undo.retire)}
    assert not {path for path in touched if setup in path.parents}
    undone = succeeded(
        service.start_rollback(
            operation,
            undo,
            old_password=b"safety-password",
            new_password=b"next-password",
        )
    )
    assert titles(chat) == {"after backup"}
    assert databases(mobile) == (LEAVES if case == "selected" else set())
    if case == "selected":
        assert titles(mobile / "chat.db") == {"after backup"}
    if case.endswith("-sandbox"):
        assert (folder / "tool_sandbox").is_dir()
    if case == "used-sandbox":
        assert all((folder / leaf).read_text() == leaf for leaf in (KEPT, *REMOVED))
    if case == "other-profile":
        assert not review.exists()
    else:
        assert log.read_text() == "changed by the user"
        assert (review / "user-note.txt").read_text() == "added by the user"
        shutil.rmtree(review)
    # The profile is whole again and can be backed up without the review folder.
    final = service.preview_backup((target,), options=options)
    assert final.complete, final.issues
    if case == "new-computer":
        # The undo's own safety copy kept what it removed, the last write included.
        operation = undone["result"]["journal_operation_id"]
        again = service.preview_rollback(
            operation,
            old_password=b"next-password",
            target=service.preview_backup((target,), options={}),
        )
        succeeded(
            service.start_rollback(
                operation,
                again,
                old_password=b"next-password",
                new_password=b"last-password",
            )
        )
        assert databases(mobile) == LEAVES
        assert titles(mobile / "chat.db") == {"written after the restore"}
    assert not network_guard.blocked_attempts()
finally:
    service.close()
print("retired and reopened")
'''


# The child bounds itself (``_run``, four times ``timeout``); this only has to
# outlast it.
@pytest.mark.timeout(2000)
@pytest.mark.parametrize(
    "case",
    [
        "run-files",
        "new-computer",
        "other-profile",
        "empty-sandbox",
        "used-sandbox",
        "selected",
    ],
)
def test_a_replacement_with_restored_run_files_can_be_undone(tmp_path, case):
    _run(tmp_path, case, "success", script=_SCRIPT, timeout=450)
