"""Opening these stores does not load the app's settings.

Importing ``tldw_chatbook.config`` starts a storage admission for the process and
creates the user's data folder. Opening a store must do neither, so PR 3345 made
imports lazy for the stores below. ``Tests/conftest.py`` loads ``config`` itself,
so each check runs in its own process, in a scratch home. For CI, this file is
listed in ``SUBSYSTEM_TESTS`` in ``scripts/ci/tier_policy.py``.
"""

import os
import subprocess
import sys
import traceback
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def chunking(folder):
    from tldw_chatbook.Chunking._template_conversion import convert_template_row
    from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase

    row = {"name": "Words", "template_json": {"base_method": "words"}}
    assert not convert_template_row(row)["deleted"]
    # A new store also runs the migration that uses the converter.
    store = MediaDatabase(folder / "media.db", "cold-owner")
    with store.transaction() as connection:
        assert connection.execute("SELECT * FROM ChunkingTemplates").fetchall()
    return store


def subscriptions(folder):
    from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB

    store = SubscriptionsDB(folder / "subscriptions.db", "cold-owner")
    # Without a threshold, this would rightly ask the settings for one.
    feed = store.add_subscription(
        name="Feed",
        type="rss",
        source="https://example.invalid/feed",
        auto_pause_threshold=7,
    )
    assert store.get_subscription(feed)["auto_pause_threshold"] == 7
    return store


def file_notes(folder):
    from tldw_chatbook.Notes.file_notes_replica import FileNotesReplica

    store = FileNotesReplica(folder / "file_notes.sqlite")
    assert store.list_active_files("root") == []
    return store


CHECKS = {check.__name__: check for check in (chunking, subscriptions, file_notes)}


@pytest.mark.parametrize("check", CHECKS)
def test_store_opens_without_the_app_settings(check, tmp_path):
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    environment = {
        **os.environ,
        "HOME": str(home),
        "USERPROFILE": str(home),
        "XDG_CONFIG_HOME": str(home / ".config"),
        "XDG_DATA_HOME": str(home / ".local/share"),
        "XDG_CACHE_HOME": str(home / ".cache"),
        "XDG_STATE_HOME": str(home / ".local/state"),
    }
    for name in (
        "TLDW_CONFIG_PATH",
        "PYTEST_CURRENT_TEST",
        "TLDW_TEST_CONFIG_ROOT",
        "TLDW_TEST_CONFIG_ROOT_OWNER",
    ):
        environment.pop(name, None)
    module = "Tests.Backup_Recovery.test_cold_owner_imports"
    child = subprocess.run(
        [sys.executable, "-m", module, check, str(tmp_path)],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert child.returncode == 0, child.stderr or child.stdout


def _show_who_imports_config(event, args):
    if event == "import" and args[0] == "tldw_chatbook.config":
        traceback.print_stack()


if __name__ == "__main__":
    from Tests import network_guard, real_profile_guard

    real_profile_guard.install()
    network_guard.install()
    sys.addaudithook(_show_who_imports_config)
    CHECKS[sys.argv[1]](Path(sys.argv[2])).close()

    assert "tldw_chatbook.config" not in sys.modules, "config was loaded"
    storage = sys.modules.get("tldw_chatbook.Backup_Recovery.storage_admission")
    assert storage is not None, "storage_admission was not loaded"
    assert not storage._startups, "a start-up admission was started"
    assert not storage._live_leases and not storage._holds
    assert not storage._operations and not storage._raw_operations
    assert not storage._retiring_holds
    assert not real_profile_guard.take_violations()
    assert not network_guard.blocked_attempts()
