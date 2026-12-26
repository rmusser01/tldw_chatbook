"""A later rollback works after a Replace restored agent run or voice files.

A restored run or voice file goes to an ``inert-...`` review folder outside the
profile. Restored legacy mobile history creates the profile's ``mobile`` folder,
and restored dictionaries its ``chat_dicts`` folder (TASK-49612).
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
GROUPS = ("conversations", "workspaces")
LEAVES = {"chat.db", "runs.db", "workspaces.db"}
case = sys.argv[1]
if case == "voice-files":
    GROUPS = ("audio", *GROUPS)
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
    return config


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.write_text(text)
    path.chmod(0o600)
    return path


def chat_dicts(config):
    return user_data_dir(read_profile_config(config)) / "chat_dicts"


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
    if case == "other-profile":
        source = profile("other", Path.home() / "other-config" / "config.toml")
        seed(target, "profile")
    # "selected" and "run-files" back up a profile without legacy history.
    history = {"selected": "runs", "run-files": "runs", "voice-files": "voices"}
    seed(source, "profile", history.get(case, "mobile"))
    voices = {}
    if case == "voice-files":
        # A folder and a single file beside the config, and the shared folder.
        voices = {
            write(path, "saved voice"): "saved voice"
            for path in (
                source.parent / "kokoro_voice_blends" / "warm.json",
                source.parent / "kokoro_voice_blends.json",
                Path.home() / ".config/tldw_cli/chatterbox_voices/voice.wav",
            )
        }
    created = case in {"new-computer", "other-profile"}
    if created:
        # The app may leave this folder empty, and seeding can make it in both
        # profiles. A restore creates it only where the target has none.
        chat_dicts(source).mkdir(mode=0o700, exist_ok=True)
        if case == "other-profile":
            write(chat_dicts(source) / "names.md", "saved dictionary")
            if chat_dicts(target).exists():
                chat_dicts(target).rmdir()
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
    replaced = succeeded(
        service.start_restore(inspection, plan, rollback_password=b"safety-password")
    )
    assert "after backup" not in titles(chat)
    if created:
        assert [path.name for path in chat_dicts(target).iterdir()] == (
            ["names.md"] if case == "other-profile" else []
        )
    assert databases(mobile) == (LEAVES if created else set())
    if case == "selected":
        assert {path for _, path in plan.retire} >= {mobile / leaf for leaf in LEAVES}

    reviews = sorted(setup.glob("inert-*"))
    restored = [path for path in setup.rglob("*") if path.is_file()]
    assert len(reviews) == (3 if voices else 1)
    assert {path.name for path in restored} == (
        {path.name for path in voices} or {"events.jsonl"}
    )
    if case == "other-profile":
        # The user has finished with the restored run files.
        shutil.rmtree(reviews[0])
    else:
        for path in restored:
            path.write_text("changed by the user")
        for review in reviews:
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
    assert not (created and chat_dicts(target).exists())
    assert {path: path.read_text() for path in voices} == voices
    if case == "other-profile":
        assert not list(setup.iterdir())
    else:
        assert {path.read_text() for path in restored} == {"changed by the user"}
        for review in reviews:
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
    "case", ["run-files", "voice-files", "new-computer", "other-profile", "selected"]
)
def test_a_replacement_with_restored_review_files_can_be_undone(tmp_path, case):
    _run(tmp_path, case, "success", script=_SCRIPT, timeout=450)
